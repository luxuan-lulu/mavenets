"""Tools for Metropolis Monte Carlo simulations."""

from typing import Callable, Optional, Sequence, List, Union
from dataclasses import dataclass
from warnings import warn
import torch
from ..data import get_default_int_encoder, SARS_COV2_SEQ
from ..util import num_changes

#--------------------------------------------- Notes 1----------------------------------------------
# 储存current MCMC state
# @dataclass: 使用后Python 会自动生成类似的 __init__()，所以你不需要手动定义。
# 用了frozen=True 就无法重新给这个对象的 attributes 赋值，比如state = State(index=0, sequence=torch.tensor([1, 2, 3]),energy=0.5）
# 你无法 state.index = 10  # FrozenInstanceError

@dataclass(frozen=True)
class State:
    """Describes the state of a simulation."""

    index: int
    sequence: torch.Tensor  # int32
    energy: Optional[float] = None

#--------------------------------------------- Notes 2----------------------------------------------
# 从当前 protein sequence 出发，一次生成 n_mutants 条候选序列，每条随机选择一个位置和一个 integer(也就是 integer对应的amino acid)进行替换
# __init__():
# Set the integer range for amino acid substitutions.
# Only one mutation per candidate is supported.

# __call__() is a Python magic method that allows an instance of a class to be called directly like a function.
# mut(start, n_mutants) automatically calls mut.__call__(start, n_mutants).
# provide start seq and number of mutants to generate, and it will return a tensor of shape (n_mutants, seq_length) containing the mutated sequences.


class IntMutate:
    """Mutates an integer sequence with a integer drawn from a uniform distribution.

    Performs transformations like [ 1, 2, 3 ] -> [ 1, 4, 3 ].
                                       ^              ^
    Only one mutation is applied each time. Multiple instances of this mutation starting
    from a single tarting sequence are performed.
    """

    def __init__(
        self,
        min_int: int,  #随机整数下限，因为是把aa转成int，然后在int上替换数字
        max_int: int,  #随机整数上限
        n_mutations: int = 1, #限制只能一次mutate一个，不然下面的code会报错
    ) -> None:
        """Store options.

        Arguments:
        ---------
        min_int:
            Minimum integer (i.e., inclusive) to use as a mutation outcome.
        max_int:
            One larger (i.e., exclusive) that the maximum integer to use as a mutation
            outcome.
        n_mutations:
            Number of positions to change in each mutation. Currently, only 1 is
            supported. Note that since multiple mutation candidates are returned, more
            than one mutation will (likely )be obtained in aggregate; however, each
            candidate sequence will mutated in a maximum of 1 times.

        """
        if n_mutations != 1:
            raise NotImplementedError("Only single mutations are supported.")
        self.n_mutations = n_mutations
        self.min_int = min_int
        self.max_int = max_int

    def __call__(self, start: torch.Tensor, n_mutants: int) -> torch.Tensor:
        """Create mutated version of input.

        Arguments:
        ---------
        start:
            Sequence to mutate. Tensor. #当前 protein sequence，shape 为 (L,)
        n_mutants:
            Number of mutants to suggest. #希望生成多少个 candidate sequences

        Returns:
        -------
        Tensor of shape (n_mutants, size) where size is the size of start.

        """
        # copy the input sequence multiple times.
        candidates = torch.tile(start, dims=(n_mutants, 1)) #根据start seq的dim来copy，第一个n_mutants代表第一个dim重复多少次也就是行，第二个1代表第二个dim也就是第二列重复一次
        # create all possible mutations in a second array
        # 在指定的范围内随机生成整数，low包含，max不包含，size是输出tensor的shape
        # .to(start) 会把 mutations 转换为与 start 相同的dtype和device
        mutations = torch.randint(self.min_int, self.max_int, size=(n_mutants,)).to(start)
        # randomly select where those mutations will be applied
        # start.shape[0]在这里就是lenth of the start seq, 但是因为不包含max，但是起始是0不是1,所以正确
        positions = torch.randint(0, start.shape[0], size=(n_mutants,)).to(start)
        # modify the start copies by copying in the generated mutations.
        # 其实就是for loop:
        # for i in range(n_mutants):
        # candidates[i, positions[i]] = mutations[i]
        # 其实要记住的是：tensor[row_indices, column_indices] = new_values, 它会自动配对
        candidates[torch.arange(n_mutants), positions] = mutations
        return candidates


#--------------------------------------------- Notes 3----------------------------------------------
# 从当前 protein sequence 出发，一次生成 n_mutants 条候选序列，每条随机选择一个位置和一个 integer(也就是 integer对应的amino acid)进行替换
# 相比于 IntMutate 的 uniform random mutation，BiasedIntMutate 引入 bias 和 WT sequence，以 bias 的概率选择 WT 对应位置的 AA，以 (1 - bias) 的概率选择 random AA，使 mutation proposals 更倾向于 WT

# __init__():
# Set the integer range for amino acid substitutions.
# Only one mutation per candidate is supported.
# 额外需要设置bias and center sequence. bias是一个0-1之间的float，表示有多大概率选择center sequence对应位置的aa来替换，而不是随机选择一个aa。center sequence就是wild type sequence。


# __call__() is a Python magic method that allows an instance of a class to be called directly like a function.
# mut(start, n_mutants) automatically calls mut.__call__(start, n_mutants).
# provide start seq and number of mutants to generate, and it will return a tensor of shape (n_mutants, seq_length) containing the mutated sequences.
# 首先 duplicate start sequence n_mutants times，然后随机选择 mutation positions 和 random amino acids，并提取 center(WT) 对应位置的 AA (fallbacks)。
# 通过 torch.where() 根据 bias 选择 fallback AA 或 random AA，最后 apply substitutions 并 return candidate sequences。


class BiasedIntMutate:
    """Mutates an integer sequence using a uniform distribution and reference sequence.

    Performs transformations like [ 1, 2, 3 ] -> [ 1, 4, 3 ].
                                       ^              ^
    Only one mutation is applied each time. Multiple instances of this mutation starting
    from a single tarting sequence are performed.

    When mutating, first a position along the sequence is elected. Then, we
    randomly decide whether to use a fallback (center) residue that was
    supplied at initialization or a random mutation. If using the fallback, we
    use the residue at the chosen position in the center sequence. If a random
    mutation, we select a random integer from a uniform distribution.

    Warning:
    -------
    Note that this is an asymmetric proposal distribution, and may modify the stationary
    distribution of simulation classes in this module.

    """

    def __init__(
        self,
        min_int: int,
        max_int: int,
        bias: float,  # 1 is only native, 0 is no bias (uniform random mutation)
        center: torch.Tensor, # the sequence to fall back to (e.g., wild type)
        n_mutations: int = 1,
    ) -> None:
        """Store options.

        Arguments:
        ---------
        min_int:
            Minimum integer (i.e., inclusive) to use as a mutation outcome.
        max_int:
            One larger (i.e., exclusive) that the maximum integer to use as a mutation
            outcome.
        n_mutations:
            Number of positions to change in each mutation. Currently, only 1 is
            supported.
        bias:
            Float between 0 and 1 characterize how often to fall back to center. If one,
            we always propose center's corresponding integer. If 0, we never propose
            center's integer.
        center:
            Sequence to fall back to.

        """
        if n_mutations != 1:
            raise NotImplementedError("Only single mutations are supported.")
        self.n_mutations = n_mutations
        self.min_int = min_int
        self.max_int = max_int
        self.bias = bias
        self.center = center

    def __call__(self, start: torch.Tensor, n_mutants: int) -> torch.Tensor:
        """Create mutated version of input.

        Arguments:
        ---------
        start:
            Sequence to mutate. Tensor.
        n_mutants:
            Number of mutants to suggest.

        Returns:
        -------
        Tensor of shape (n_mutants, size) where size is the size of start.

        """
        # copy the input sequence multiple times.
        candidates = torch.tile(start, dims=(n_mutants, 1))
        # create all possible random mutations in a second array
        mutations = torch.randint(self.min_int, self.max_int, size=(n_mutants,)).to(start)
        # randomly select where those mutations will be applied
        positions = torch.randint(0, start.shape[0], size=(n_mutants,)).to(start)
        # given those positions, get what they would correspond to in the center
        # 这是新加的一步 compare to IntMutate, 保存每条 candidate 所选position 在 WT sequence 中对应的 amino acid
        fallbacks = self.center[positions]
        # randomly select one of the mutations or the center items
        # torch.where(condition, x, y)意思是如果 condition 为 True(也就是生成的随机float比bias大)，则取 x，否则取 y
        changes = torch.where(torch.rand(size=(n_mutants,), device=fallbacks.device) < self.bias, fallbacks, mutations)
        # apply changes to copied input sequence
        candidates[torch.arange(n_mutants), positions] = changes
        return candidates


#--------------------------------------------- Notes 4----------------------------------------------
# Calculate the Metropolis acceptance probability for proposed sequences. 
# Metropolis 是 Metropolis-Hastings 的特殊情况，适用于 symmetric proposal: q(new | old) = q(old | new)
# P_accept = min(1, exp(-β * ΔF)), deltas = F(Xnew) - F(Xold).
# beta > 0 favors lower energy; beta < 0 favors higher energy.
# compute exp(-beta * deltas), then clip values at 1 将 acceptance probability 限制在 [0, 1]


def _metropolis_crit(
    deltas: torch.Tensor, beta: Union[torch.Tensor, float]
) -> torch.Tensor:
    """Apply metropolis criteria.

    Applies metroplis criteria given an array of energy differences. The
    targeted density is assumed to be proportional to exp(-beta U(.)); deltas
    contains deltas: = U(proposed) - U(starting). We return
    `min(1, p(proposed)/p(start))`.

    Arguments:
    ---------
    deltas:
        Difference in energy between proposed and starting sequence.
    beta:
        Beta of the targeted distribution.

    Returns:
    -------
    Torch tensor of calculated criteria.

    """
    vals = torch.exp(-beta * deltas)
    return torch.clip(vals, max=1.0)


#--------------------------------------------- Notes 5----------------------------------------------
# 从当前 protein sequence 出发，一次生成 batch_size 条 mutation candidates，通过 ML-predicted energy 和 Metropolis acceptance criterion 决定是否接受 mutation。
# 如果提供 center (WT) 和 max_distance_to_center，则拒绝超过最大 mutation distance 的 candidates；如果 avoid_null_step=True，则排除没有实际发生 mutation 的 candidates。最终只选择第一个 accepted candidate，并更新 simulation State.

# __init__():
# 设置 model (预测 energy)、proposer (生成 candidates，如 IntMutate)、
# batch_size (num_mutants)、beta，以及 optional constraints: center + max_distance_to_center (限制与 WT 的 mutation distance), avoid_null_step (排除没有实际变化的 proposals), compile (是否使用 torch.compile 加速).

# _step():
# 从当前 State (inp) 中提取 starting sequence (inp.sequence)，并初始化 beta, 然后通过 proposer 从同一个 starting sequence 生成 batch_size 条 candidates。
# 然后使用 model 预测 starting sequence 和所有 candidates 的 energy，计算 Δ，再通过 _metropolis_crit()计算 acceptance probabilities。
# 使用 torch.rand() 产生随机数，判断每条 candidate 是否 accepted。如果提供 center 和 max_distance_to_center，拒绝超过最大 mutation distance 的 candidates；如果 avoid_null_step=True，则排除没有实际变化的 candidates。
# 使用 torch.nonzero() 找到 accepted candidate indices，只选择第一个 accepted candidate，更新 State(sequence, energy, index),  index 增加 first accepted candidate 的位置 + 1
# 如果全部 rejected，则保留原 sequence，index 增加 batch_size；

# step():
# 调用 _step() 执行 batched Metropolis update；
# 如果 compile=True，则通过 torch.compile() 编译以加速计算。

# __call__():
# Python magic method，使 MetStep instance 可以像 function 一样调用。
# stepper(state) 等价于 stepper.step(state)。


class MetStep:
    """Performs a batched Metropolis update.

    May correspond to more than a single formal accept/reject step.

    Given an input sequence, a proposer object is used to create multiple move
    candidates.  These candidates, and the input sequence, are fed into the
    model to predict their energy. The Metropolis criteria is evaluated on all
    of the candidates,  and the first candidate giving a stochastic accept is
    isolated as the returned sequence.

    The index of the returned sequence is the index of the input sequence plus
    the number of implied steps. For example, if 5 candidates are being evaluated
    and acceptance decisions look like this: [False, True, False, True, True], the
    second candidate is returned with an implied decision increment of 2 (since
    we rejected the first candidate). If no acceptance decision is generated,
    the input sequence is returned with a suitably incremented index.

    Note that this class does NOT calculate a Metropolis-Hastings step, only a
    Metropolis step. Using an asymmetric proposal distribution will modify
    the stationary distribution of the Markov Chain.
    """

    def __init__(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        proposer: Callable[[torch.Tensor, int], torch.Tensor],
        batch_size: int = 512,
        beta: float = 1.0,
        center: Optional[torch.Tensor] = None,
        max_distance_to_center: Optional[int] = None,
        avoid_null_step: bool = True,
        compile: bool = False,
    ) -> None:
        """Store options.

        Arguments:
        ---------
        model:
            Callable (likely a torch.nn.Module) that maps Tensors to Tensors. Treated
            as the energy in the definition of a Boltzmann distribution.
        proposer:
            Callable that takes a sequence of shape (size,) and returns
            candidates of shape (n_candidates, size) to evaluate the Metropolis criteria
            on.  Likely IntMutate or BiasedIntMutate.
        batch_size:
            Number of candidates to evaluate when taking steps.
        beta:
            Probability density is assumed to proportional to exp(-beta U), where
            U is the output of model.
        center:
            If center is provided, proposals which would move the system further than
            max_distance_to_center are rejected. Both or neither center and
            max_distance_to_center may be not-none. Distance is the number of shared
            elements, not euclidean distance.
        max_distance_to_center:
            see center argument.
        avoid_null_step:
            If True, when looking for steps, any step that suggests no movement is
            rejected. This should be set to True to accelerate computation, but may
            be useful for debugging. It should not affect the distribution of
            configurations targeted.
        compile:
            Whether to use torch.compile to speed up computation. Usually improves
            performance, but may make debugging harder.

        """
        self.model = model
        self.proposer = proposer
        self.batch_size = batch_size
        self._beta = beta
        self.beta: Optional[torch.Tensor] = None
        self.compile = compile
        self._compiled_step: Optional[Callable] = None

        if center is not None and max_distance_to_center is None:   #在使用 center 时，同时指定最大允许的 mutation distance
            raise ValueError(
                "center sequence was provided but max_distance_to_center "
                "was unset. Either provide both or neither."
            )
        if center is None:
            self.bcast_center = None
        else:
            self.bcast_center = torch.unsqueeze(center, 0)   #torch.unsqueeze(input, dim) 将 input tensor 在第dim维增加一个维度，从 (L,) 变成 shape (1, L)，方便后续与 candidates tensor 做broadcasting.
        self.max_distance_to_center = max_distance_to_center
        self.avoid_null_step = avoid_null_step

    def _step(self, inp: State) -> State:
        """Return new simulation state."""
        # get starting sequence
        start = inp.sequence
        # convert beta as tensor on same device as start
        if self.beta is None:
            self.beta = torch.tensor(self._beta, device=start.device)
        # get candidates (这个batch size其实就是IntMutate或BiasedIntMutate的n_mutants)
        cands = self.proposer(start, self.batch_size)
        # get energy of starting sequence
        # model 通常希望接收一个 batch，而不是单独一条 sequence。所以None 表示增加一个 dimension, 让 start 的 shape 从 (L,) 变成 (1, L)，这样就可以作为一个 batch 输入到 model 中。
        start_e = inp.energy                             ## Added by LW
        # Indentify non-null candidates before model predcition
        non_null = torch.any(cands != start, dim=1)  
        # get energy of non-null candidates
        if torch.any(non_null):
            pred_es = self.model(cands[non_null])
            next_es = torch.full((cands.shape[0],), start_e, device=pred_es.device, dtype=pred_es.dtype)
            next_es[non_null] = pred_es
        else:
            next_es = torch.full((cands.shape[0],), start_e, device=start.device)  ## Added by LW 
        # get metropolis crits
        deltas = next_es - start_e
        crits = _metropolis_crit(deltas, self.beta)
        # do random check for acceptance
        variates = torch.rand(*crits.shape, device=start.device)
        # whether each sample would be an accept based on energy
        acceptances = variates < crits
        # if any acceptances would be to far in distance, reject them
        if self.bcast_center is not None:
            # get which samples would be far
            mask = num_changes(self.bcast_center, cands) <= self.max_distance_to_center
            # boolean and
            acceptances = acceptances * mask

        if self.avoid_null_step:
            acceptances = acceptances & non_null     ## Added by LW

        # see if any samples were accepted
        which_sample = torch.nonzero(acceptances, as_tuple=True)[0]
        # if no sample was accepted, return original sample with incremented index
        if which_sample.shape[0] == 0:
            new = State(index=inp.index + self.batch_size, sequence=start, energy=inp.energy)
        # else return new state using first accepted sample
        else:
            new = State(index=int(inp.index + which_sample[0] + 1),sequence=cands[which_sample[0]].clone(), energy=next_es[which_sample[0]].item()) #.item: 把单元素 Tensor 转换成普通 Python 数字
        return new

    def step(self, inp: State) -> State:
        """Make a single Metropolis update.

        May correspond to multiple Metropolis updates in the implied
        Markov chain.
        """
        if self.compile:
            if self._compiled_step is None:
                self._compiled_step = torch.compile(self._step)
            return self._compiled_step(inp)
        else:
            return self._step(inp)

    def __call__(self, inp: State) -> State:
        """Make a single Metropolis update.

        May correspond to multiple Metropolis updates in the implied
        Markov chain.
        """
        return self.step(inp)


#--------------------------------------------- Notes 6----------------------------------------------
# 通过反复调用 MetStep 来运行完整的 MCMC simulation，从 starting protein sequence 出发，每次连续执行 jump_stride 次 MetStep，仅记录最后返回的 State，直到超过指定的 n_steps.

# __init__():
# 创建 MetStep，设置 model、proposer、batch_size、beta，以及 optional constraints
# jump_stride 控制每隔多少次 MetStep 调用记录一个 frame；默认 jump_stride=1。如果 jump_stride>1，中间 States 不会被记录，因此无法准确使用 index weighting 恢复 distribution。

# propagate():
# 从当前 State 出发，连续调用 n_jumps 次 MetStep，每次将上一次返回的 State 作为下一次的 starting State。 最终只返回最后一个 State，不保存中间 States。
# 注意：n_jumps 是 MetStep 的调用次数，不是实际 MCMC proposal steps。

# run():
# n_steps (目标 MCMC proposal steps 数量), start (MCMC simulation 的 initial protein sequence), device (指定 Tensor 使用的 CPU/GPU)。
# 使用 torch.no_grad() 关闭 gradient tracking。
# 将 starting protein sequence 转换为 integer-encoded Tensor。并且初始化 State(index=0, sequence=start_tensor)，并保存到frames。
# 通过 while loop 反复调用 propagate(jump_stride, state)，每次将返回的 State 添加到 frames。这里的jump_stride 就是n_jumps，表示每次 propagate 执行多少次 MetStep。
# 当 State.index > n_steps 时停止 simulation，最终返回 List[State]。


class MetSim:
    """Perform a simulation composed of Metropolis moves.

    Distribution is assumed to be of the form `exp(- beta U(.))`, where
    `U` is a user-supplied callable.  Repeatedly applies MetStep.

    Recovering the Boltzmann Distribution
    -------------------------------------
    When using batch_size > 1, the recorded frames do not directly represent
    samples from the Boltzmann distribution. However, you can recover the
    correct distribution by weighting each frame by the index difference to
    the next frame::

        frames = sim.run(n_steps=n_steps, start=start, device=device)
        counts = Counter()
        for i in range(len(frames) - 1):
            state_value = frames[i].sequence[0].item()
            weight = frames[i + 1].index - frames[i].index
            counts[state_value] += weight

    This works because the index field tracks the position in the underlying
    Markov chain, including implicit rejections within batches.

    Warning: This index weighting approach only works correctly when
    jump_stride=1. With jump_stride > 1, intermediate frames are skipped
    and the weighting information is lost.
    """

    def __init__(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        proposer: Callable[[torch.Tensor, int], torch.Tensor],
        batch_size: int = 4096,
        beta: float = 1.0,
        center: Optional[torch.Tensor] = None,
        max_distance_to_center: Optional[int] = None,
        compile: bool = False,
        avoid_null_step: bool = True,
        jump_stride: int = 1,
    ) -> None:
        """Initialze stepper and store options.

        Arguments:
        ---------
        model:
            Callable that represents the energy of a given sequence.
        proposer:
            Callable that takes a sequence of shape (size,) and returns
            candidates of shape (n_candidates, size) to evaluate the Metropolis criteria
            on.  Likely IntMutate or BiasedIntMutate.
        batch_size:
            Number of candidates to evaluate when taking steps.
        beta:
            Probability density is assumed to proportional to exp(-beta U), where
            U is the output of model.
        center:
            Passed to MetStep.  If center is provided, proposals which would
            move the system further than max_distance_to_center are rejected.
            Both or neither center and max_distance_to_center may be not-none.
            Distance is the number of shared elements, not euclidean distance.
        max_distance_to_center:
            see center argument.
        compile:
            Whether to use torch.compile to speed up computation. Usually improves
            performance, but may make debugging harder.
        jump_stride:
            Only a subset of jumps are recorded; this value controls how many.
            For example, 5 implies that the state every 5 jumps is recorded. Note
            that jumps are not the same as the underlying steps in the Markov
            chain; see MetStep for more information.

            WARNING: Using jump_stride > 1 prevents accurate recovery of the
            Boltzmann distribution via index weighting, because intermediate
            frames are skipped. Only use jump_stride > 1 when you need trajectory
            snapshots and do not require equilibrium statistics. Default is 1.

        """
        self.stepper = MetStep(
            model=model,
            proposer=proposer,
            batch_size=batch_size,
            beta=beta,
            center=center,
            max_distance_to_center=max_distance_to_center,
            compile=compile,
            avoid_null_step=avoid_null_step
        )
        self.jump_stride = jump_stride

        if jump_stride != 1:
            warn(
                f"jump_stride={jump_stride} prevents accurate recovery of the "
                "Boltzmann distribution via index weighting. Use jump_stride=1 "
                "for equilibrium statistics, or ignore this warning if you only "
                "need trajectory snapshots.",
                UserWarning,
                stacklevel=2,
            )

    def propagate(self, n_jumps: int, start: State) -> State:
        """Propagate the chain forward in time.

        Arguments:
        ---------
        n_jumps:
            Number of jumps to perform.
        start:
            State object to start jumps from.

        Returns:
        -------
        State instance.

        """
        frame = start
        for _ in range(n_jumps):
            frame = self.stepper(frame)
        return frame

    def run(
        self,
        n_steps: int,
        start: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> List[State]:
        """Run a simulation.

        Arguments:
        ---------
        n_steps:
            Approximate number of chain steps to run the simulation for: the final
            returned State will have index larger than this.
        start:
            Sequence to start simulation from. If None (default), the integer-encoded
            wild type SARS COV2 sequence is used.
        device:
            torch Device to default to when creating tensors. Likely "cpu" or "cuda".

        Returns:
        -------
        List of State instances.

        """
        with torch.no_grad():
            if start is None:
                start_tensor = (
                    get_default_int_encoder()
                    .encode(SARS_COV2_SEQ, tensor=True)
                    .to(device)
                )
            else:
                start_tensor = torch.tensor(start, device=device)
            frames = []
            start_e = self.stepper.model(start_tensor[None, :]).item()     ## Added by LW
            state = State(index=0, sequence=start_tensor, energy=start_e)
            frames.append(state)
            while True:
                state = self.propagate(self.jump_stride, state) #从当前 State 出发，执行 jump_stride 次 MetStep
                frames.append(state)
                if state.index > n_steps:
                    break
        return frames
