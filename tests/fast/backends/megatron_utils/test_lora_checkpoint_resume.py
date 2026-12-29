"""A LoRA checkpoint gives back what was saved, or the load fails.

The save and load code is the real one. The stand-ins copy the two things in Megatron that matter here: its checkpoint load
falls back to the base model when a directory has no tracker file, and its DistributedOptimizer trains an fp32 copy of the
weights, which ``state_dict()`` leaves out together with Adam's moments.
"""

import sys
from argparse import Namespace
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from megatron.core.optimizer import ChainedOptimizer, DistributedOptimizer, distrib_optimizer
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

from miles.backends.megatron_utils import checkpoint, lora_utils
from miles.utils import megatron_bridge_utils

BASE_IN_CHECKPOINT = 1.0
LINEAR_IN = "module.linear_qkv.adapter.linear_in.weight"


class _Chunk(torch.nn.Module):
    """One DDP-wrapped model chunk: a frozen layer and, with LoRA, its bf16 adapter under Megatron-Bridge's names."""

    def __init__(self, *, adapter: float | None):
        super().__init__()
        layer = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.zeros_(layer.weight).requires_grad_(False)
        if adapter is not None:
            linears = {"linear_in": torch.nn.Linear(4, 2, bias=False), "linear_out": torch.nn.Linear(2, 4, bias=False)}
            layer.adapter = torch.nn.ModuleDict(linears).to(torch.bfloat16)
            for param in layer.adapter.parameters():
                torch.nn.init.constant_(param, adapter)
        self.module = torch.nn.Module()
        self.module.linear_qkv = layer

    def adapter(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().clone() for name, p in self.named_parameters() if ".adapter." in name}


class _DistributedOptimizer(DistributedOptimizer):
    """Adam on an fp32 copy of the parameters. Like Megatron's with FusedAdam, it counts the step in the param group, and
    ``load_state_dict`` allocates the moments without writing them (NaN here, so that using them shows)."""

    def __init__(self, params: list[torch.nn.Parameter]):
        self.params = params
        self.masters = [p.detach().float().clone() for p in params]
        self.optimizer = SimpleNamespace(param_groups=[{"params": self.masters}], state=defaultdict(dict))
        self.is_stub_optimizer = False
        self.config = None

    @staticmethod
    def init_state_fn(optimizer, config=None):
        for master in optimizer.param_groups[0]["params"]:
            if not optimizer.state[master]:
                optimizer.state[master].update(exp_avg=torch.zeros_like(master), exp_avg_sq=torch.zeros_like(master))

    def state_dict(self):
        (group,) = self.optimizer.param_groups
        return {"optimizer": {"param_groups": [{k: v for k, v in group.items() if k != "params"}]}}

    def load_state_dict(self, state_dict):
        (group,) = state_dict["optimizer"]["param_groups"]
        self.optimizer.param_groups = [{**group, "params": self.masters}]
        for master in self.masters:
            if not self.optimizer.state[master]:
                unwritten = torch.full_like(master, float("nan"))
                self.optimizer.state[master].update(exp_avg=unwritten.clone(), exp_avg_sq=unwritten)

    def get_parameter_state_dp_reshardable(self):
        return {"params": [{"param": master, **self.optimizer.state[master]} for master in self.masters]}

    def load_parameter_state_from_dp_reshardable(self, state_dict):
        for master, saved in zip(self.masters, state_dict["params"], strict=True):
            for key, tensor in {"param": master, **self.optimizer.state[master]}.items():
                tensor.copy_(saved[key])

    def reload_model_params(self, state_dict=None):
        for param, master in zip(self.params, self.masters, strict=True):
            master.copy_(param.detach())

    def train(self, grad: float):
        (group,) = self.optimizer.param_groups
        group["step"] = group.get("step", 0) + 1
        self.init_state_fn(self.optimizer)
        for param, master in zip(self.params, self.masters, strict=True):
            state = self.optimizer.state[master]
            state["exp_avg"].lerp_(torch.full_like(master, grad), 0.1)
            state["exp_avg_sq"].lerp_(torch.full_like(master, grad**2), 0.05)
            unbiased = state["exp_avg"] / (1 - 0.9 ** group["step"])
            scale = (state["exp_avg_sq"] / (1 - 0.95 ** group["step"])).sqrt() + 1e-8
            master.sub_(0.1 * unbiased / scale)
            param.data.copy_(master)


class _GpuParameter(torch.nn.Parameter):
    is_cuda = True  # HybridDeviceOptimizer offloads only what is on the GPU


class _OffloadedOptimizer(DistributedOptimizer):
    """``--optimizer-cpu-offload``: Megatron's own save and load methods, over its own HybridDeviceOptimizer."""

    def __init__(self, params: list[torch.nn.Parameter]):
        for param in params:
            param.__class__ = _GpuParameter
        self.optimizer = HybridDeviceOptimizer(
            [{"params": params, **dict.fromkeys(distrib_optimizer.param_group_identifier_keys, 1.0)}],
            offload_fraction=1.0,
            cpu_optimizer_cls=torch.optim.AdamW,
            param_update_in_fp32=True,
            pin_cpu_grads=False,
            overlap_cpu_optimizer_d2h_h2d=False,
            lr=0.1,
        )
        self.init_state_fn = self.grad_scaler = self._optimizer_state_offloader = None
        self.is_stub_optimizer = False
        self.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=True, fp16=False)
        self.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        # one rank, so it owns every parameter whole
        self.model_param_group_index_map = {param: (0, i) for i, param in enumerate(params)}
        param_map = {param: {"gbuf_local": SimpleNamespace(start=0, end=param.numel())} for param in params}
        self.gbuf_ranges = [{torch.bfloat16: [{"param_map": param_map}]}]
        self.per_bucket_numel = self.per_bucket_numel_unpadded = [sum(param.numel() for param in params)]

    def train(self, grad: float):
        for param in self.model_param_group_index_map:
            param.grad = torch.full_like(param, grad)
        self.optimizer.step()


class _Scheduler:
    def __init__(self):
        self.num_steps = 0

    def state_dict(self):
        return {"num_steps": self.num_steps}

    def load_state_dict(self, state_dict):
        self.num_steps = state_dict["num_steps"]


class _Run:
    """A model with its optimizer and scheduler, the way the actor holds them."""

    def __init__(self, args: Namespace, *, adapter: float | None):
        self.args, self.chunk, self.scheduler = args, _Chunk(adapter=adapter), _Scheduler()
        params = [p for p in self.chunk.parameters() if p.requires_grad]
        optimizer_cls = _OffloadedOptimizer if args.optimizer_cpu_offload else _DistributedOptimizer
        self.parts = [optimizer_cls(params[:1]), optimizer_cls(params[1:])]
        self.optimizer = ChainedOptimizer(self.parts)

    def train(self, *grads: float) -> dict[str, torch.Tensor]:
        for grad in grads:
            for part in self.parts:
                part.train(grad)
            self.scheduler.num_steps += 1
        return self.chunk.adapter()

    def moments(self) -> list[torch.Tensor]:
        states = [state for part in self.parts for state in part.optimizer.state.values()]
        return [state[key].clone() for state in states for key in ("exp_avg", "exp_avg_sq")]

    def save(self, iteration: int) -> Path:
        checkpoint.save_checkpoint_with_lora(iteration, [self.chunk], self.optimizer, self.scheduler)
        return Path(self.args.save) / f"iter_{iteration:07d}"

    def load(self, path: Path, *, load_optimizer: bool) -> dict:
        """The actor's own method: a load into a live model."""
        from miles.backends.megatron_utils.actor import MegatronTrainRayActor

        actor = SimpleNamespace(
            args=self.args,
            model=[self.chunk],
            optimizer=self.optimizer,
            opt_param_scheduler=self.scheduler,
            _enable_weight_backup=False,
        )
        return MegatronTrainRayActor.load_checkpoint(actor, str(path), load_optimizer=load_optimizer)

    def start(self, checkpointing_context: dict | None = None) -> int:
        """What initialize_model_and_optimizer does with ``--load`` and ``--lora-adapter-path``."""
        iteration, _ = checkpoint.load_checkpoint(
            [self.chunk], self.optimizer, self.scheduler, checkpointing_context, skip_load_to_model_and_opt=False
        )
        return iteration


@pytest.fixture
def megatron_loads() -> list[tuple[str, bool]]:
    """Each load by Megatron: from where, and whether as the weights of a base model only."""
    return []


@pytest.fixture
def args(tmp_path, monkeypatch, megatron_loads) -> Namespace:
    base = tmp_path / "base_torch_dist"
    base.mkdir()
    (base / "latest_checkpointed_iteration.txt").write_text("release")
    # as parse_args leaves them for a LoRA run that starts from the base model
    args = Namespace(
        load=str(base),
        ref_load=str(base),
        pretrained_checkpoint=str(base),
        save=str(tmp_path / "save"),
        no_load_optim=False,
        no_load_rng=False,
        finetune=False,
        lora_rank=2,
        lora_alpha=2,
        lora_dropout=0.0,
        lora_adapter_path=None,
        target_modules=None,
        hf_checkpoint="unused",
        megatron_to_hf_mode="bridge",
        optimizer_cpu_offload=False,
    )

    def megatron_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context, skip_load_to_model_and_opt):
        megatron_loads.append((args.load, args.finetune and args.no_load_optim and args.no_load_rng))
        if not (Path(args.load) / "latest_checkpointed_iteration.txt").is_file():
            args.finetune = True  # "attempting to finetune with checkpoint in" args.pretrained_checkpoint
        for chunk in ddp_model:
            chunk.module.linear_qkv.weight.data.fill_(BASE_IN_CHECKPOINT)
        if optimizer is not None:
            optimizer.reload_model_params()
        return 0, 0

    rank0 = SimpleNamespace(rank=0)
    parallel_state = SimpleNamespace(effective_dp=rank0, cp=rank0, tp=rank0, pp=rank0)
    bridge = ModuleType("megatron.bridge")
    hf_export = SimpleNamespace(export_adapter_weights=lambda *_, **__: iter(()))
    bridge.AutoBridge = SimpleNamespace(from_hf_pretrained=lambda *_, **__: hf_export)
    monkeypatch.setitem(sys.modules, "megatron.bridge", bridge)
    # the actor's module imports these two, and the CPU CI has neither
    for package, name in (("torch_memory_saver", "torch_memory_saver"), ("mooncake.engine", "TransferEngine")):
        stub = ModuleType(package)
        setattr(stub, name, None)
        monkeypatch.setitem(sys.modules, package, stub)
    monkeypatch.setattr(megatron_bridge_utils, "patch_megatron_model", nullcontext)
    monkeypatch.setattr(lora_utils, "get_parallel_state", lambda: parallel_state)
    monkeypatch.setattr(checkpoint, "get_args", lambda: args)
    monkeypatch.setattr(checkpoint, "_load_checkpoint_megatron", megatron_load)
    return args


@pytest.fixture
def trained(args) -> _Run:
    run = _Run(args, adapter=2.0)
    run.train(1.0, 1.0, 1.0)
    return run


def _assert_same(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _fresh_optimizer_on(chunk: _Chunk, args: Namespace) -> _Run:
    run = _Run(args, adapter=0.0)
    run.chunk.load_state_dict(chunk.state_dict())
    run.optimizer.reload_model_params()
    return run


def _edit(path: Path, change) -> None:
    state = torch.load(path, weights_only=False)
    change(state)
    torch.save(state, path)


class TestLoraAdapterPath:
    """``--lora-adapter-path``: the base model from ``--load``, then the adapter on top."""

    def test_a_resumed_run_trains_on_as_if_never_interrupted(self, args, trained):
        """Without the moments in the checkpoint, Adam resumes on unwritten memory and the next step is wrong."""
        saved = trained.chunk.adapter()
        args.lora_adapter_path = str(trained.save(3) / "adapter")
        run = _Run(args, adapter=0.0)

        assert run.start() == 3

        _assert_same(run.chunk.adapter(), saved)
        assert run.chunk.module.linear_qkv.weight.unique().tolist() == [BASE_IN_CHECKPOINT]
        assert run.scheduler.num_steps == 3
        _assert_same(run.moments(), trained.moments())
        _assert_same(run.train(-0.2), trained.train(-0.2))
        _assert_same(run.train(-0.2), trained.train(-0.2))

    def test_a_checkpoint_from_before_the_first_step(self, args):
        """No step has made Adam's state yet, so there is none to copy: it is zero."""
        untrained = _Run(args, adapter=2.0)
        args.lora_adapter_path = str(untrained.save(0) / "adapter")
        run = _Run(args, adapter=0.0)

        assert run.start() == 0

        _assert_same(run.train(1.0), untrained.train(1.0))

    def test_a_critic_has_no_adapter_to_load(self, args, trained):
        """LoRA is enabled for the whole job, but the critic is built without it: no adapter of its own to match."""
        args.lora_adapter_path = str(trained.save(3) / "adapter")
        critic = _Run(args, adapter=None)

        critic.start()

        assert critic.chunk.module.linear_qkv.weight.unique().tolist() == [BASE_IN_CHECKPOINT]


@pytest.mark.parametrize("steps_before", [0, 2], ids=["new_model", "live_model"])
class TestOptimizerCpuOffload:
    """``--optimizer-cpu-offload``: the optimizer steps on copies in host memory, which a load has to reach as well."""

    @pytest.fixture(autouse=True)
    def offload(self, args, monkeypatch):
        args.optimizer_cpu_offload = True
        # this runs without a GPU, and Megatron looks for transformer_engine to know how the step is stored
        monkeypatch.setattr(torch.cuda, "current_stream", MagicMock)
        monkeypatch.setattr(torch.cuda, "stream", nullcontext)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
        monkeypatch.setattr(distrib_optimizer, "HAVE_APEX_OR_TE", True)

    def test_a_resumed_run_trains_on_as_if_never_interrupted(self, args, trained, steps_before):
        """The host copies kept the old weights, and wrote them back over the loaded adapter."""
        saved, moments = trained.chunk.adapter(), trained.moments()
        args.lora_adapter_path = str(trained.save(3) / "adapter")
        run = _Run(args, adapter=20.0)
        run.train(*[5.0] * steps_before)

        assert run.start() == 3

        _assert_same(run.chunk.adapter(), saved)
        _assert_same(run.moments(), moments)
        _assert_same(run.train(-0.2), trained.train(-0.2))
        _assert_same(run.train(-0.2), trained.train(-0.2))

    def test_a_checkpoint_from_before_the_first_step(self, args, steps_before):
        """There is no state to save yet, not even the fp32 weights: the save raised a KeyError."""
        untrained, never_saved = _Run(args, adapter=2.0), _Run(args, adapter=2.0)
        args.lora_adapter_path = str(untrained.save(0) / "adapter")
        run = _Run(args, adapter=20.0)
        run.train(*[5.0] * steps_before)

        assert run.start() == 0

        expected = never_saved.train(1.0, -0.2)
        _assert_same(untrained.train(1.0, -0.2), expected)
        _assert_same(run.train(1.0, -0.2), expected)


class TestACheckpointThatCannotBeRestored:
    """The load raises, and leaves the adapter as it was."""

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda state: state.pop("parameter_state", None), id="saved_without_the_moments"),
            pytest.param(lambda state: state.update(optimizer=None), id="saved_without_optimizer"),
        ],
    )
    def test_a_resume_without_the_optimizer_state(self, args, trained, change):
        """Going on would train with moments nobody saved. The weights alone still load."""
        path = trained.save(3) / "adapter"
        _edit(path / "training_state_rank0.pt", change)
        self._assert_refused(args, path, RuntimeError, "optimizer state")

        args.no_load_optim = True
        run = _Run(args, adapter=0.0)
        run.start()
        _assert_same(run.chunk.adapter(), trained.chunk.adapter())

    def test_a_resume_without_a_training_state_file(self, args, trained):
        """This was skipped: training went on with a fresh optimizer, from iteration 0."""
        path = trained.save(3) / "adapter"
        (path / "training_state_rank0.pt").unlink()
        self._assert_refused(args, path, RuntimeError, "optimizer state")

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(lambda state: state.pop(LINEAR_IN), id="missing"),
            pytest.param(lambda state: state.update({"module.linear_proj.adapter.x": torch.ones(1)}), id="unexpected"),
            pytest.param(lambda state: state.update({LINEAR_IN: torch.ones(1, 4)}), id="broadcastable_shape"),
        ],
    )
    def test_the_adapter_of_another_lora(self, args, trained, change):
        """Names that didn't match were skipped, and a smaller tensor was broadcast, in a load that reported success."""
        path = trained.save(3) / "adapter"
        _edit(path / "adapter_megatron_tp0_pp0.pt", change)
        self._assert_refused(args, path, RuntimeError, "does not match")

    def test_an_adapter_in_hf_format_only(self, args, trained):
        """This was a warning, and training started from a fresh adapter."""
        path = trained.save(3) / "adapter"
        (path / "adapter_megatron_tp0_pp0.pt").unlink()
        self._assert_refused(args, path, FileNotFoundError, "HF PEFT")

    @staticmethod
    def _assert_refused(args, path, error, match):
        args.lora_adapter_path = str(path)
        run = _Run(args, adapter=20.0)
        before = run.chunk.adapter()

        with pytest.raises(error, match=match):
            run.start()

        _assert_same(run.chunk.adapter(), before)


class TestLoadIntoALiveModel:
    """The actor's load_checkpoint on an ``iter_N`` directory, which holds the adapter and no base model."""

    def test_a_full_load_trains_on_as_if_never_interrupted(self, args, trained, megatron_loads):
        """Megatron falls back to the base model for such a directory: the load reported success with the old adapter."""
        saved, path = trained.chunk.adapter(), trained.save(3)
        run = _Run(args, adapter=20.0)

        assert run.load(path, load_optimizer=True) == {"success": True, "iteration": 3}

        assert megatron_loads == [(args.ref_load, True)]
        assert run.chunk.module.linear_qkv.weight.unique().tolist() == [BASE_IN_CHECKPOINT]
        _assert_same(run.chunk.adapter(), saved)
        assert run.scheduler.num_steps == 3
        _assert_same(run.train(-0.2), trained.train(-0.2))

    def test_a_weights_only_load_trains_on_from_the_loaded_weights(self, args, trained):
        """An optimizer that keeps its old fp32 copy writes the old adapter back at the next step."""
        saved, path = trained.chunk.adapter(), trained.save(3)
        run = _Run(args, adapter=20.0)

        assert run.load(path, load_optimizer=False) == {"success": True, "iteration": 0}

        _assert_same(run.chunk.adapter(), saved)
        _assert_same(run.train(-0.2), _fresh_optimizer_on(trained.chunk, args).train(-0.2))

    def test_a_weights_only_load_leaves_the_optimizer_state_alone(self, args, trained):
        """Weights only is not a reset: the run keeps its own moments, step count and schedule."""
        path = trained.save(3)
        run = _Run(args, adapter=20.0)
        run.train(5.0)
        moments = run.moments()

        run.load(path, load_optimizer=False)

        _assert_same(run.moments(), moments)
        assert [part.optimizer.param_groups[0]["step"] for part in run.parts] == [1, 1]
        assert run.scheduler.num_steps == 1

    def test_an_iteration_without_an_adapter_fails(self, args, tmp_path):
        """With neither a tracker file nor an adapter, Megatron's fallback reported success with the base model."""
        path = tmp_path / "save" / "iter_0000003"
        path.mkdir(parents=True)
        (path / "common.pt").write_text("")

        with pytest.raises(FileNotFoundError, match="iter_0000003/adapter"):
            _Run(args, adapter=2.0).load(path, load_optimizer=False)

    @pytest.mark.parametrize("adapter, tracker", [(None, False), (2.0, True)], ids=["without_lora", "a_base_model"])
    def test_other_checkpoints_still_load_through_megatron(self, args, tmp_path, megatron_loads, adapter, tracker):
        """Only a LoRA save takes the new path: not a model without LoRA, nor a base model saved as an ``iter_N``."""
        path = tmp_path / "save" / "iter_0000003"
        path.mkdir(parents=True)
        (path / ("latest_checkpointed_iteration.txt" if tracker else "common.pt")).write_text("3")

        _Run(args, adapter=adapter).load(path, load_optimizer=True)

        assert megatron_loads == [(str(path), False)]


def test_recovery_from_memory_does_not_read_the_disk(args, trained, megatron_loads):
    """A recovery takes its state from its peers, whatever ``--load`` names."""
    args.load = str(trained.save(3))
    run = _Run(args, adapter=20.0)
    before = run.chunk.adapter()

    run.start({"local_checkpoint_manager": object()})

    assert megatron_loads == [(args.load, False)]
    _assert_same(run.chunk.adapter(), before)


def test_a_new_model_with_its_base_in_hf_format(args, trained, monkeypatch):
    """Without ``--ref-load`` there is no converted base model: it comes from ``--hf-checkpoint``, through the bridge."""
    base = Path(args.save).parent / "hf_base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    args.ref_load, args.hf_checkpoint = None, str(base)
    args.fp16, args.bf16, args.load_main_params_from_ckpt = False, True, False
    loaded_from = []
    bridge = SimpleNamespace(load_hf_weights=lambda _: None)
    args.load = str(trained.save(3))
    args.no_load_optim = args.no_load_rng = args.finetune = True
    monkeypatch.setattr(
        sys.modules["megatron.bridge"].AutoBridge,
        "from_hf_pretrained",
        lambda source, **_: loaded_from.append(source) or bridge,
    )
    run = _Run(args, adapter=0.0)

    assert run.start() == 0

    assert loaded_from == [str(base)]
    _assert_same(run.chunk.adapter(), trained.chunk.adapter())
