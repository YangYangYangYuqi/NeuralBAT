import torch
import torch.nn as nn
from snntorch._neurons.neurons import _SpikeTensor, _SpikeTorchConv, SpikingNeuron
# from warnings import warn
from .RepConv1d import *
import time


def get_matrix_elem_num(matrix):
    if isinstance(matrix, tuple) or isinstance(matrix, list):
        num = 1
        for dim in matrix:
            num *= dim
        return num
    elif isinstance(matrix, int):
        return matrix
    else:
        raise ValueError("matrix must be a tuple, list or int")

class CustomLIF(SpikingNeuron):
    """Parent class for leaky integrate and fire neuron models."""

    def __init__(
        self,
        time_step,
        shape,
        tau_mem,
        threshold=1.0,
        spike_grad=None,
        surrogate_disable=False,
        init_hidden=False,
        inhibition=False,
        learn_timescales_mem=True,
        learn_threshold=False,
        reset_mechanism="subtract",
        state_quant=False,
        output=False,
        graded_spikes_factor=1.0,
        learn_graded_spikes_factor=False,
        dtype=torch.float32,
        regs=None,
        name="CustomLIF",
        # record_forward_time=False,
        record_forward_time=True,
        batch_size=1,
        dropout_p=None,
        initial_state=False,
        TC_mem_het_init="Uniform",
    ):
        super().__init__(
            threshold,
            spike_grad,
            surrogate_disable,
            init_hidden,
            inhibition,
            learn_threshold,
            reset_mechanism,
            state_quant,
            output,
            graded_spikes_factor,
            learn_graded_spikes_factor,
        )
        self.time_step = time_step
        self.dtype = dtype
        self.learn_timescales_mem = learn_timescales_mem
        self.name = name
        self.record_forward_time = record_forward_time
        self.batch_size = batch_size
        self.initial_state = initial_state
        self.TC_mem_het_init=TC_mem_het_init

        # 设置LIF层的形状
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = shape
        self.num_unit = get_matrix_elem_num(shape) # 获取LIF层大小

        # self.store_state_sequences = ["spk","syn","mem"]
        # self.store_state_sequences = ["spk","syn","mem","inp"]
        self.store_state_sequences = ["spk"]
        self.stored_sequences_ = {}
        self.states = {}

        # 注册参数：tau_mem
        self._lif_register_buffer(
            tau_mem,
            learn_timescales_mem,
        )
        self._reset_mechanism = reset_mechanism

        # 设置droupout rate
        if dropout_p is not None:
            self.dropout = nn.Dropout(dropout_p)
        else:
            self.dropout = None

        # 设置代理梯度
        if spike_grad is None:
            self.spike_grad = self.ATan.apply
        else:
            self.spike_grad = spike_grad
        if self.surrogate_disable:
            self.spike_grad = self._surrogate_bypass

        # 设置正则化项
        if regs is None:
            self.regularizers = []
        else:
            self.regularizers = regs

        # self.reset_neuron_state(self.batch_size)
        self.reset_record_time()

    def get_regularizer_loss(self):
        # 使用更高效的正则化损失计算，避免中间张量
        if not self.regularizers:
            # 预分配零张量避免重复创建
            if not hasattr(self, '_zero_reg_loss'):
                self._zero_reg_loss = torch.tensor(0.0, device=self.dcy_mem.device, dtype=self.dtype)
            return self._zero_reg_loss

        reg_loss = torch.zeros(1, device=self.dcy_mem.device, dtype=self.dtype)
        for reg in self.regularizers:
            reg_loss += reg(self)
        return reg_loss

    def get_state_sequence(self, key):
        seq = self.stored_sequences_[key]
        # if this a list of states, concatenate it along time dimension and store result as tensor for caching
        if isinstance(seq, list):
            if not seq:
                return seq
            target_device = self.dcy_mem.device
            max_batch = max(s.shape[0] for s in seq)
            padded = []
            for s in seq:
                if s.shape[0] < max_batch:
                    pad = torch.zeros((max_batch,) + s.shape[1:], device=target_device, dtype=s.dtype)
                    pad[: s.shape[0]] = s.to(target_device)
                    padded.append(pad)
                else:
                    padded.append(s.to(target_device))
            seq = torch.stack(padded, dim=1)
            self.stored_sequences_[key] = seq
        return seq

    def fire(self, mem):
        """Generates spike if mem > threshold.
        Returns spk."""

        # if self.state_quant:
        #     mem = self.state_quant(mem)

        mem_shift = mem - self.threshold
        spk = self.spike_grad(mem_shift)

        # if not self.graded_spikes_factor==1:
        #     spk = spk * self.graded_spikes_factor

        return spk

    # 注册参数：tau_mem
    def _lif_register_buffer(self,tau_mem,learn_timescales_mem):
        """Set variables as learnable parameters else register them in the
        buffer."""
        self._tau_mem_buffer(tau_mem, learn_timescales_mem)

    # 注册参数：tau_mem
    def _tau_mem_buffer(self, tau_mem, learn_timescales_mem):
        if not isinstance(tau_mem, torch.Tensor):
            tau_mem = torch.as_tensor(tau_mem)  # TODO: or .tensor() if no copy
        if learn_timescales_mem:
            # mem_param = torch.rand(self.shape, dtype=self.dtype, requires_grad=True)
            if self.TC_mem_het_init == "Uniform":
                mem_param = torch.rand(
                    self.shape, dtype=self.dtype, requires_grad=True
                )
            elif self.TC_mem_het_init == "Gaussian":
                mem_param = torch.randn(
                    self.shape, dtype=self.dtype, requires_grad=True
                )
            elif self.TC_mem_het_init == "Constant":
                mem_param = torch.ones(
                    self.shape, dtype=self.dtype, requires_grad=True
                )

            self.mem_param = nn.Parameter(mem_param)
        self.register_buffer("tau_mem", tau_mem)

    def _V_register_buffer(self, V, learn_V):
        if V is not None:
            if not isinstance(V, torch.Tensor):
                V = torch.as_tensor(V)
        if learn_V:
            self.V = nn.Parameter(V)
        else:
            self.register_buffer("V", V)

    def reset_neuron_state(self,batch_size, reset_neuron_state=True):
        self.batch_size = batch_size
        return self.init_tau(reset_neuron_state)

    def init_tau(self, reset_neuron_state=True):

        softplus = torch.nn.Softplus()
        dcy_mem = torch.exp(-self.time_step /
                            (self.tau_mem * softplus(self.mem_param)))
        scl_mem = 1.0 - dcy_mem
        self.register_buffer("dcy_mem", dcy_mem)
        self.register_buffer("scl_mem", scl_mem)

        self.clear_stored_sequences_()

        int_shape = (self.batch_size,) + self.shape
        if reset_neuron_state:
            if self.init_hidden:
                self.spk, self.mem = self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
                return
            else:
                return self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
        else:
            if self.init_hidden:
                self.spk = self.spk.detach()
                self.mem = self.mem.detach()
                return
            else:
                return self.spk.detach(), self.mem.detach()

    def clear_stored_sequences_(self):
        # Re-initialize the dictionary to ensure each DataParallel replica has its own instance
        self.stored_sequences_ = {}
        for key in self.store_state_sequences:
            self.stored_sequences_[key] = []

    def reset_record_time(self):
        if self.record_forward_time:
            # 记录时间
            self.time_stored = {}
            self.time_stored["fire_reset"] = []
            self.time_stored["dynamic"] = []
            self.time_stored["to_end"] = []
            self.time_stored["1_step_in_LIF"] = []

    def reset_between_trial(self, batch_indices):
        # Create a boolean mask where True indicates indices to be reset
        batch_size = self.spk.shape[0]
        mask = torch.zeros(batch_size, dtype=torch.bool, device=self.spk.device)
        mask[batch_indices] = True
        
        # Expand mask to match the shape of the states for broadcasting if necessary
        # Assuming state shape is (batch, ...) so broadcasting usually works with just (batch,) mask
        # But let's reshape for safety if needed. For now, broadcasting (batch,) to (batch, features...) works.
        mask_expanded = mask.view(-1, *([1] * (self.spk.ndim - 1)))

        # Determine the reset values
        if self.initial_state and self.initial_state.get("spk") is not None:
            reset_spk = self.initial_state["spk"]
            # If initial_state is a tensor, ensure it matches dimensions or is broadcastable
        else:
            reset_spk = torch.zeros_like(self.spk)

        if self.initial_state and self.initial_state.get("mem") is not None:
            reset_mem = self.initial_state["mem"]
        else:
            reset_mem = torch.zeros_like(self.mem)

        # Use torch.where to select between reset values and current values without in-place modification
        new_spk = torch.where(mask_expanded, reset_spk, self.spk)
        new_mem = torch.where(mask_expanded, reset_mem, self.mem)

        if self.init_hidden:
            self.spk = new_spk
            self.mem = new_mem
            return
        else:
            return new_spk, new_mem


    @staticmethod
    def init_leaky():
        """
        Used to initialize mem as an empty SpikeTensor.
        ``init_flag`` is used as an attribute in the forward pass to convert
        the hidden states to the same as the input.
        """
        mem = _SpikeTensor(init_flag=False)

        return mem

    @staticmethod
    def init_rleaky():
        """
        Used to initialize spk and mem as an empty SpikeTensor.
        ``init_flag`` is used as an attribute in the forward pass to convert
        the hidden states to the same as the input.
        """
        spk = _SpikeTensor(init_flag=False)
        mem = _SpikeTensor(init_flag=False)

        return spk, mem

    @staticmethod
    def init_synaptic():
        """Used to initialize syn and mem as an empty SpikeTensor.
        ``init_flag`` is used as an attribute in the forward pass to convert
        the hidden states to the same as the input.
        """

        syn = _SpikeTensor(init_flag=False)
        mem = _SpikeTensor(init_flag=False)

        return syn, mem

    @classmethod
    def init_rsynaptic(cls, shape, initial_state=False, **kwargs):
        # spk = _SpikeTensor(init_flag=False)
        # syn = _SpikeTensor(init_flag=False)
        # mem = _SpikeTensor(init_flag=False)
        if initial_state and initial_state.get("spk") is not None:
            spk = cls.prepare_state_tensor_(shape, init=initial_state["spk"], **kwargs)
        else:
            spk = cls.prepare_state_tensor_(shape, **kwargs)

        if initial_state and initial_state.get("mem") is not None:
            mem = cls.prepare_state_tensor_(shape, init=initial_state["mem"], **kwargs)
        else:
            mem = cls.prepare_state_tensor_(shape, **kwargs)

        return spk, mem

    @staticmethod
    def prepare_state_tensor_(shape, state=None, init=0.0, device="cpu", dtype="float32"):
        """Prepares a state tensor by either initializing it or copying the previous one.

        Args:
            shape (int or tuple or torch.Size): Shape of the state. If an int is provided it is treated as a single-dimension shape.
            state (torch.Tensor or None): The previous state tensor if one exists.
            init (float): Numerical value to init tensor with (default: 0.0).
            device (str or torch.device): Device on which to create the tensor (default: "cpu").
            dtype (torch.dtype or str): Data type for the tensor (e.g. torch.float32 or "float32").

        Returns:
            torch.Tensor: A tensor with the requested shape, device and dtype.
        """

        if state is not None:
            if state.size() == shape:
                new_state = state.detach()
            else:
                state_tensor = state.detach()
                if state_tensor.size(0) != shape[0] and len(state_tensor.size()) > 0:
                    state_tensor = state_tensor.mean(dim=0, keepdim=True)
                new_state = state_tensor.expand(shape).clone()
        else:
            if isinstance(init, torch.Tensor):
                init_tensor = init.clone().detach().to(device=device, dtype=dtype)
                if init_tensor.size() != shape:
                    if init_tensor.size(0) != shape[0] and len(init_tensor.size()) > 0:
                        init_tensor = init_tensor.mean(dim=0, keepdim=True)
                    new_state = init_tensor.expand(shape).clone()
                else:
                    new_state = init_tensor
            elif init:
                new_state = init * \
                            torch.ones(shape, device=device,
                                       dtype=dtype)
            else:
                new_state = torch.zeros(
                    size=shape, device=device, dtype=dtype)

        return new_state

    @staticmethod
    def init_lapicque():
        """
        Used to initialize mem as an empty SpikeTensor.
        ``init_flag`` is used as an attribute in the forward pass to convert
        the hidden states to the same as the input.
        """

        return CustomLIF.init_leaky()

    @staticmethod
    def init_alpha():
        """Used to initialize syn_exc, syn_inh and mem as an empty SpikeTensor.
        ``init_flag`` is used as an attribute in the forward pass to convert
        the hidden states to the same as the input.
        """
        syn_exc = _SpikeTensor(init_flag=False)
        syn_inh = _SpikeTensor(init_flag=False)
        mem = _SpikeTensor(init_flag=False)

        return syn_exc, syn_inh, mem

    @staticmethod
    def get_reset(spk):
        reset = spk.detach()
        # reset = spk.clone().detach()
        return reset



class CustomSynapticLIF(CustomLIF):
    """Parent class for leaky integrate and fire neuron models."""

    def __init__(
        self,
        tau_syn,
        learn_timescales_syn=True,
        stork_like=False,
        TC_syn_het_init="Uniform",
        **kwargs
    ):
        super(CustomSynapticLIF, self).__init__(
        **kwargs
        )
        self.learn_timescales_syn = learn_timescales_syn
        self.stork_like = stork_like
        self.TC_syn_het_init = TC_syn_het_init
        self._syn_register_buffer(tau_syn, learn_timescales_syn)


    def init_tau(self, reset_neuron_state=True):

        softplus = torch.nn.Softplus()
        dcy_mem = torch.exp(-self.time_step /
                            (self.tau_mem * softplus(self.mem_param)))
        dcy_syn = torch.exp(-self.time_step /
                            (self.tau_syn * softplus(self.syn_param)))
        scl_mem = 1.0 - dcy_mem
        scl_syn = 1.0 - dcy_syn
        self.register_buffer("dcy_mem", dcy_mem)
        self.register_buffer("dcy_syn", dcy_syn)
        self.register_buffer("scl_mem", scl_mem)
        self.register_buffer("scl_syn", scl_syn)

        self.clear_stored_sequences_()

        int_shape = (self.batch_size,) + self.shape
        if reset_neuron_state:
            if self.init_hidden:
                self.spk, self.syn, self.mem = self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
                return
            else:
                return self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
        else:
            if self.init_hidden:
                self.spk = self.spk.detach()
                self.syn = self.syn.detach()
                self.mem = self.mem.detach()
                return
            else:
                return self.spk.detach(), self.syn.detach(), self.mem.detach()

    def reset_between_trial(self, batch_indices):
        batch_size = self.spk.shape[0]
        mask = torch.zeros(batch_size, dtype=torch.bool, device=self.spk.device)
        mask[batch_indices] = True
        mask_expanded = mask.view(-1, *([1] * (self.spk.ndim - 1)))

        if self.initial_state and self.initial_state.get("spk") is not None:
             reset_spk = self.initial_state["spk"]
        else:
            reset_spk = torch.zeros_like(self.spk)

        if self.initial_state and self.initial_state.get("mem") is not None:
             reset_mem = self.initial_state["mem"]
        else:
            reset_mem = torch.zeros_like(self.mem)

        if self.initial_state and self.initial_state.get("syn") is not None:
             reset_syn = self.initial_state["syn"]
        else:
            reset_syn = torch.zeros_like(self.syn)

        new_spk = torch.where(mask_expanded, reset_spk, self.spk)
        new_mem = torch.where(mask_expanded, reset_mem, self.mem)
        new_syn = torch.where(mask_expanded, reset_syn, self.syn)

        if self.init_hidden:
            self.spk = new_spk
            self.mem = new_mem
            self.syn = new_syn
            return
        else:
            return new_spk, new_mem, new_syn

    def _syn_register_buffer(self, tau_syn, learn_timescales_syn):
        if not isinstance(tau_syn, torch.Tensor):
            tau_syn = torch.as_tensor(tau_syn)
        if learn_timescales_syn:
            # syn_param = torch.rand(self.shape, dtype=self.dtype, requires_grad=True)

            if self.TC_syn_het_init == "Uniform":
                syn_param = torch.rand(
                    self.shape, dtype=self.dtype, requires_grad=True
                )
            elif self.TC_syn_het_init == "Gaussian":
                syn_param = torch.randn(
                    self.shape, dtype=self.dtype, requires_grad=True
                )
            elif self.TC_syn_het_init == "Constant":
                syn_param = torch.ones(
                    self.shape, dtype=self.dtype, requires_grad=True
                )

            self.syn_param = nn.Parameter(syn_param)
        self.register_buffer("tau_syn", tau_syn)

    # @staticmethod
    # def custom_SpikeTorchConv(*args, shape, batch_size, device):
    #     """Convert SpikeTensor to torch.Tensor of the same size as ``input_``."""
    #
    #     states = []
    #     # if len(input_.size()) == 0:
    #     #     _batch_size = 1  # assume batch_size=1 if 1D input
    #     # else:
    #     #     _batch_size = input_.size(0)
    #     shape = (batch_size,)+shape
    #     if (
    #         len(args) == 1 and type(args) is not tuple
    #     ):  # if only one hidden state, make it iterable
    #         args = (args,)
    #     for arg in args:
    #         arg = arg.to("cpu")
    #         arg = torch.Tensor(arg)  # wash away the SpikeTensor class
    #         arg = torch.zeros(shape, requires_grad=True, device=device)
    #         states.append(arg)
    #     if len(states) == 1:  # otherwise, list isn't unpacked
    #         return states[0]
    #
    #     return states

    def _synaptic_forward_cases(self, mem, syn):
        if mem is not False or syn is not False:
            raise TypeError(
                "When `init_hidden=True`, Synaptic expects 1 input argument."
            )

    @classmethod
    def init_rsynaptic(cls, shape, initial_state=False, **kwargs):
        # spk = _SpikeTensor(init_flag=False)
        # syn = _SpikeTensor(init_flag=False)
        # mem = _SpikeTensor(init_flag=False)
        if initial_state and initial_state.get("spk") is not None:
            spk = cls.prepare_state_tensor_(shape, init=initial_state["spk"], **kwargs)
        else:
            spk = cls.prepare_state_tensor_(shape, **kwargs)

        if initial_state and initial_state.get("syn") is not None:
            syn = cls.prepare_state_tensor_(shape, init=initial_state["syn"], **kwargs)
        else:
            syn = cls.prepare_state_tensor_(shape, **kwargs)

        if initial_state and initial_state.get("mem") is not None:
            mem = cls.prepare_state_tensor_(shape, init=initial_state["mem"], **kwargs)
        else:
            mem = cls.prepare_state_tensor_(shape, **kwargs)

        return spk, syn, mem



class CustomLI(CustomSynapticLIF):

    def __init__(
            self,
            # tau_syn,
            # learn_timescales_syn=True,
            # stork_like=False,
            name="CustomLI",
            TC_syn_het_init="Constant",
            TC_mem_het_init="Constant",
            **kwargs,
    ):
        super(CustomLI, self).__init__(
            name=name,
            TC_syn_het_init=TC_syn_het_init,
            TC_mem_het_init=TC_mem_het_init,
            **kwargs
        )
        # self.store_state_sequences = ["syn", "mem"]
        self.store_state_sequences = ["mem"]
        self.threshold = None
        self.learn_threshold = False


    def forward(self, input_, syn=False, mem=False):

        if not self.init_hidden:
            assert syn.shape==mem.shape==input_.shape, "When `init_hidden=False`, Synaptic expects syn, mem and input_ to have the same shape."

            new_syn, new_mem = self._base_state_function(input_, syn, mem)

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            self.states["mem"] = new_mem
            self.states["syn"] = new_syn
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])

            if self.output:
                return new_syn.to(self.dtype), new_mem.to(self.dtype)
            else:
                return new_mem.to(self.dtype)

        # intended for truncated-BPTT where instance variables are hidden
        # states
        if self.init_hidden:
            self._synaptic_forward_cases(mem, syn)

            new_syn, new_mem = self._base_state_function_hidden(input_)

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            self.states["syn"] = self.syn = new_syn
            self.states["mem"] = self.mem = new_mem
            self.states["inp"] = input_
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])

            if self.output:
                return self.syn, self.mem
            else:
                return self.mem

    def _base_state_function(self, input_, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return base_fn_syn, base_fn_mem

    def _base_state_function_hidden(self, input_):
        base_fn_syn = self.dcy_syn * self.syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * self.mem + self.scl_mem * self.syn
        else:
            base_fn_mem = self.dcy_mem * self.mem + self.scl_mem * base_fn_syn
        return base_fn_syn, base_fn_mem


    def init_tau(self, reset_neuron_state=True):

        softplus = torch.nn.Softplus()
        dcy_mem = torch.exp(-self.time_step /
                            (self.tau_mem * softplus(self.mem_param)))
        dcy_syn = torch.exp(-self.time_step /
                            (self.tau_syn * softplus(self.syn_param)))
        scl_mem = 1.0 - dcy_mem
        scl_syn = 1.0 - dcy_syn
        self.register_buffer("dcy_mem", dcy_mem)
        self.register_buffer("dcy_syn", dcy_syn)
        self.register_buffer("scl_mem", scl_mem)
        self.register_buffer("scl_syn", scl_syn)

        self.clear_stored_sequences_()

        int_shape = (self.batch_size,) + self.shape
        if reset_neuron_state:
            if self.init_hidden:
                self.syn, self.mem = self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
                return
            else:
                return self.init_rsynaptic(int_shape, self.initial_state, device=self.dcy_mem.device, dtype=self.dtype)
        else:
            if self.init_hidden:
                self.syn = self.syn.detach()
                self.mem = self.mem.detach()
                return
            else:
                return self.syn.detach(), self.mem.detach()

    def reset_between_trial(self, batch_indices):
        batch_size = self.mem.shape[0]
        mask = torch.zeros(batch_size, dtype=torch.bool, device=self.mem.device)
        mask[batch_indices] = True
        mask_expanded = mask.view(-1, *([1] * (self.mem.ndim - 1)))

        if self.initial_state and self.initial_state.get("mem") is not None:
             reset_mem = self.initial_state["mem"]
        else:
            reset_mem = torch.zeros_like(self.mem)

        if self.initial_state and self.initial_state.get("syn") is not None:
             reset_syn = self.initial_state["syn"]
        else:
            reset_syn = torch.zeros_like(self.syn)

        new_mem = torch.where(mask_expanded, reset_mem, self.mem)
        new_syn = torch.where(mask_expanded, reset_syn, self.syn)

        if self.init_hidden:
            self.mem = new_mem
            self.syn = new_syn
            return
        else:
            return new_mem, new_syn

    @classmethod
    def detach_hidden(cls):
        """Returns the hidden states, detached from the current graph.
        Intended for use in truncated backpropagation through time where
        hidden state variables are instance variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn.detach_()
                cls.instances[layer].mem.detach_()

    @classmethod
    def reset_hidden(cls):
        """Used to clear hidden state variables to zero.
        Intended for use where hidden state variables are instance
        variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn = _SpikeTensor(init_flag=False)
                cls.instances[layer].mem = _SpikeTensor(init_flag=False)

    # @staticmethod
    # def init_rsynaptic(initial_state):
    #     """
    #     Used to initialize spk, syn and mem as an empty SpikeTensor.
    #     ``init_flag`` is used as an attribute in the forward pass to convert
    #     the hidden states to the same as the input.
    #     """
    #
    #     # if initial_state:
    #     #     syn = _SpikeTensor(initial_state["syn"],init_flag=False)
    #     #     mem = _SpikeTensor(initial_state["mem"],init_flag=False)
    #     # else:
    #     #     syn = _SpikeTensor(init_flag=False)
    #     #     mem = _SpikeTensor(init_flag=False)
    #     syn = _SpikeTensor(init_flag=False)
    #     mem = _SpikeTensor(init_flag=False)
    #
    #     return syn, mem
    @classmethod
    def init_rsynaptic(cls, shape, initial_state=False, **kwargs):
        if initial_state and initial_state.get("syn") is not None:
            syn = cls.prepare_state_tensor_(shape, init=initial_state["syn"], **kwargs)
        else:
            syn = cls.prepare_state_tensor_(shape, **kwargs)

        if initial_state and initial_state.get("mem") is not None:
            mem = cls.prepare_state_tensor_(shape, init=initial_state["mem"], **kwargs)
        else:
            mem = cls.prepare_state_tensor_(shape, **kwargs)

        return syn, mem

class CustomSynaptic(CustomSynapticLIF):

    def __init__(
            self,
            name="CustomSynaptic",
            **kwargs
    ):
        super(CustomSynaptic, self).__init__(
            name=name,
            **kwargs
        )

    def forward(self, input_, syn=False, mem=False):
        if self.record_forward_time:
            t_start_all = time.time()
            t_start = time.time()

        if not self.init_hidden:
            assert syn.shape==mem.shape==input_.shape, "When `init_hidden=False`, Synaptic expects syn, mem and input_ to have the same shape."

            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(mem.size(0), mem)
                else:
                    new_spk = self.fire(mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = self.states["spk"].clone().detach()
            if self.record_forward_time:
                self.time_stored["fire_reset"].append(time.time() - t_start)
                t_start = time.time()

            # new_syn, new_mem = self._build_state_function(input_, syn, mem)
            new_syn = self.dcy_syn * syn + input_
            if self.stork_like:
                # 使用上一时刻的syn来计算mem的值
                new_mem = (self.dcy_mem * mem + self.scl_mem * syn) * (1.0 - self.reset)
            else:
                # 使用更新后的syn来计算mem的值
                new_mem = (self.dcy_mem * mem + self.scl_mem * new_syn) * (1.0 - self.reset)
            if self.record_forward_time:
                self.time_stored["dynamic"].append(time.time() - t_start)
                t_start = time.time()

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.states["spk"] = spk
            self.states["mem"] = new_mem
            self.states["syn"] = new_syn
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])
            if self.record_forward_time:
                self.time_stored["to_end"].append(time.time() - t_start)
                self.time_stored["1_step_in_LIF"].append(time.time() - t_start_all)

            if self.output:
                return spk, new_syn, new_mem
            else:
                return spk

        # intended for truncated-BPTT where instance variables are hidden states
        if self.init_hidden:
            self._synaptic_forward_cases(mem, syn)

            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(self.mem.size(0), self.mem)
                else:
                    new_spk = self.fire(self.mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = self.spk.clone().detach()

            # new_syn, new_mem = self._build_state_function_hidden(input_)
            new_syn = self.dcy_syn * self.syn + input_
            if self.stork_like:
                new_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
            else:
                new_mem = (self.dcy_mem * self.mem + self.scl_mem * new_syn) * (1 - self.reset)

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(self.mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.spk = self.states["spk"] = spk
            self.syn = self.states["syn"] = new_syn
            self.mem = self.states["mem"] = new_mem
            self.states["inp"] = input_
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])

            if self.output:
                return self.spk, self.syn, self.mem
            else:
                return self.spk

    # 还没改完
    def _base_state_function(self, input_, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return base_fn_syn, base_fn_mem

    # 还没改完
    def _base_state_reset_zero(self, input_, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return 0, base_fn_mem

    # 还没改完
    def _build_state_function(self, input_, syn, mem):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function(input_, syn, mem),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn, base_fn_mem = self._base_state_function(input_, syn, mem)
            state_fn = tuple(
                map(
                    lambda x, y: x - self.reset * y,
                    (base_fn_syn, base_fn_mem),
                    # 这个地方和snn torch不同，发放时保留突触状态
                    (0, base_fn_mem),
                )
            )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function(input_, syn, mem)
        else:
            raise ValueError("Invalid reset mechanism")
        return state_fn

    # 还没改完
    def _base_state_function_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return base_fn_syn, base_fn_mem

    # 还没改完
    def _base_state_reset_zero_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return 0, base_fn_mem

    # 还没改完
    def _build_state_function_hidden(self, input_):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function_hidden(input_),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn = self.dcy_syn * self.syn + input_
            if self.stork_like:
                # 使用上一时刻的syn来计算mem的值
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
            else:
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1 - self.reset)
            return base_fn_syn, base_fn_mem
            # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
            # state_fn = (base_fn_syn, base_fn_mem-(self.reset * base_fn_mem))
            # state_fn = tuple(
            #     map(
            #         lambda x, y: x - self.reset * y,
            #         (base_fn_syn, base_fn_mem),
            #         # 这个地方和snn torch不同，发放时保留突触状态
            #         (0, base_fn_mem),
            #     )
            # )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function_hidden(input_)
        else:
            raise ValueError("Invalid reset mechanism")
        return state_fn

    @classmethod
    def detach_hidden(cls):
        """Returns the hidden states, detached from the current graph.
        Intended for use in truncated backpropagation through time where
        hidden state variables are instance variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn.detach_()
                cls.instances[layer].mem.detach_()

    @classmethod
    def reset_hidden(cls):
        """Used to clear hidden state variables to zero.
        Intended for use where hidden state variables are instance
        variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn = _SpikeTensor(init_flag=False)
                cls.instances[layer].mem = _SpikeTensor(init_flag=False)

class CustomRSynaptic(CustomSynapticLIF):

    def __init__(
        self,
        # tau_syn,
        V=1.0,
        all_to_all=True,
        recurrent_bias=False,
        linear_features=None,
        conv2d_channels=None,
        kernel_size=None,
        # learn_timescales_syn=True,
        learn_recurrent=True,
        # stork_like=False,
        bnFlag=True,
        name="CustomRSynaptic",
        **kwargs
    ):

        super(CustomRSynaptic, self).__init__(
            name=name,
            **kwargs
        )
        self.all_to_all = all_to_all
        self.learn_recurrent = learn_recurrent
        self.recurrent_bias = recurrent_bias

        # bn params
        self.bnFlag=bnFlag

        # linear params
        self.linear_features = linear_features

        # Conv2d params
        self.kernel_size = kernel_size
        self.conv2d_channels = conv2d_channels

        # catch cases
        self._rsynaptic_init_cases()

        # initialize recurrent connections
        if self.all_to_all:  # init all-all connections
            self._init_recurrent_net()
        else:  # initialize 1-1 connections
            self._V_register_buffer(V, learn_recurrent)
            self._init_recurrent_one_to_one()

        if not learn_recurrent:
            self._disable_recurrent_grad()



    def forward(self, input_, spk=False, syn=False, mem=False):

        if not self.init_hidden:
            Warning("Using instance variables for hidden states is recommended. See `init_hidden` argument.")
            # assert spk.shape==syn.shape==mem.shape==input_.shape, "When `init_hidden=False`, Synaptic expects syn, mem and input_ to have the same shape."


            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(mem.size(0), mem)
                else:
                    new_spk = self.fire(mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = spk.clone().detach()
            # new_syn, new_mem = self._build_state_function(input_, spk, syn, mem) # 更新膜电位和突触电位，并根据rest标志进行复位
            new_syn = self.dcy_syn * syn + input_ + self.recurrent(spk)
            if self.stork_like:
                # 使用上一时刻的syn来计算mem的值
                new_mem = self.dcy_mem * mem + self.scl_mem * syn
            else:
                # 使用更新后的syn来计算mem的值
                new_mem = self.dcy_mem * mem + self.scl_mem * new_syn

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.states["spk"] = spk
            self.states["mem"] = new_mem
            self.states["syn"] = new_syn
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])


            if self.output:
                return spk, new_syn, new_mem
            else:
                return spk

        # intended for truncated-BPTT where instance variables are hidden states
        if self.init_hidden:
            self._rsynaptic_forward_cases(spk, mem, syn)

            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(self.mem.size(0), self.mem)
                else:
                    new_spk = self.fire(self.mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = self.spk.clone().detach()

            # new_syn, new_mem = self._build_state_function_hidden(input_)
            new_syn = self.dcy_syn * self.syn + input_ + self.recurrent(self.spk)
            if self.stork_like:
                new_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
            else:
                new_mem = (self.dcy_mem * self.mem + self.scl_mem * new_syn) * (1 - self.reset)

            if self.state_quant:
                new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(self.mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.states["spk"] = self.spk = spk
            self.states["mem"] = self.syn = new_syn
            self.states["syn"] = self.mem = new_mem

            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])


            if self.output:
                return self.spk, self.syn, self.mem
            else:
                return self.spk

    def _init_recurrent_net(self):
        if self.all_to_all:
            if self.linear_features:
                self._init_recurrent_linear()
            elif self.kernel_size is not None:
                self._init_recurrent_conv2d()
        else:
            self._init_recurrent_one_to_one()

    def _init_recurrent_linear(self):
        # self.recurrent = nn.Linear(self.linear_features,
        #                            self.linear_features,
        #                            bias=self.recurrent_bias,
        #                            )
        if self.bnFlag:
            self.recurrent = RepVGGLinearBlock1d(
                self.linear_features,
                self.linear_features,
                out_channels=self.shape[0],
                bias=self.recurrent_bias,
                identity=False,
            )
        else:
            self.recurrent = linear_reshape(self.linear_features,
                                   self.linear_features,
                                   out_channels=self.shape[0],
                                   bias=self.recurrent_bias,
                                   )


    def _init_recurrent_conv2d(self):
        self._init_padding()
        self.recurrent = nn.Conv2d(
            in_channels=self.conv2d_channels,
            out_channels=self.conv2d_channels,
            kernel_size=self.kernel_size,
            padding=self.padding,
            bias=self.recurrent_bias,
        )

    def _init_padding(self):
        if type(self.kernel_size) is int:
            self.padding = self.kernel_size // 2, self.kernel_size // 2
        else:
            self.padding = self.kernel_size[0] // 2, self.kernel_size[1] // 2

    def _init_recurrent_one_to_one(self):
        self.recurrent = RecurrentOneToOne(self.V)

    def _disable_recurrent_grad(self):
        for param in self.recurrent.parameters():
            param.requires_grad = False

    def _base_state_function(self, input_, spk, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_ + self.recurrent(spk)
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return base_fn_syn, base_fn_mem

    def _base_state_reset_zero(self, input_, spk, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_ + self.recurrent(spk)
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return 0, base_fn_mem

    def _build_state_function(self, input_, spk, syn, mem):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function(input_, spk, syn, mem),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn, base_fn_mem = self._base_state_function(input_, spk, syn, mem)
            state_fn = tuple(
                map(
                    lambda x, y: x - self.reset * y,
                    (base_fn_syn, base_fn_mem),
                    # 这个地方和snn torch不同，发放时保留突触状态
                    (0, base_fn_mem),
                )
            )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function(input_, spk, syn, mem)
        return state_fn

    def _base_state_function_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
                + self.recurrent(self.spk)
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return base_fn_syn, base_fn_mem

    def _base_state_reset_zero_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
                + self.recurrent(self.spk)
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return 0, base_fn_mem

    def _build_state_function_hidden(self, input_):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function_hidden(input_),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn = self.dcy_syn * self.syn + input_ + self.recurrent(self.spk)
            if self.stork_like:
                # 使用上一时刻的syn来计算mem的值
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1-self.reset)
            else:
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1-self.reset)
            state_fn = (base_fn_syn, base_fn_mem)
            # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
            # state_fn = (base_fn_syn, base_fn_mem-(self.reset*base_fn_mem))
            # state_fn = tuple(
            #     map(
            #         lambda x, y: x - self.reset * y,
            #         (base_fn_syn, base_fn_mem),
            #         # 这个地方和snn torch不同，发放时保留突触状态
            #         (0, base_fn_mem),
            #     )
            # )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function_hidden(input_)
        return state_fn

    def _rsynaptic_forward_cases(self, spk, mem, syn):
        if mem is not False or syn is not False or spk is not False:
            raise TypeError(
                "When `init_hidden=True`, RSynaptic expects 1 input argument."
            )

    def _rsynaptic_init_cases(self):
        all_to_all_bool = bool(self.all_to_all)
        linear_features_bool = self.linear_features
        conv2d_channels_bool = bool(self.conv2d_channels)
        kernel_size_bool = bool(self.kernel_size)

        if all_to_all_bool:
            if not (linear_features_bool):
                if not (conv2d_channels_bool or kernel_size_bool):
                    raise TypeError(
                        "When `all_to_all=True`, RSynaptic requires either "
                        "`linear_features` or (`conv2d_channels` and "
                        "`kernel_size`) to be specified. The shape should "
                        "match the shape of the output spike of the layer."
                    )
                elif conv2d_channels_bool ^ kernel_size_bool:
                    raise TypeError(
                        "`conv2d_channels` and `kernel_size` must both be "
                        "specified. The shape of `conv2d_channels` should "
                        "match the shape of the output spikes."
                    )
            elif (linear_features_bool and kernel_size_bool) or (
                linear_features_bool and conv2d_channels_bool
            ):
                raise TypeError(
                    "`linear_features` cannot be specified at the same time "
                    "as `conv2d_channels` or `kernel_size`. A linear layer "
                    "and conv2d layer cannot both be specified at the same "
                    "time."
                )
        else:
            if (
                linear_features_bool
                or conv2d_channels_bool
                or kernel_size_bool
            ):
                raise TypeError(
                    "When `all_to_all`=False, none of `linear_features`, "
                    "`conv2d_channels`, or `kernel_size` should be specified. "
                    "The weight `V` is used instead."
                )

    @classmethod
    def detach_hidden(cls):
        """Returns the hidden states, detached from the current graph.
        Intended for use in truncated backpropagation through time where
        hidden state variables are instance variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomRSynaptic):
                cls.instances[layer].syn.detach_()
                cls.instances[layer].mem.detach_()

    @classmethod
    def reset_hidden(cls):
        """Used to clear hidden state variables to zero.
        Intended for use where hidden state variables are instance
        variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomRSynaptic):
                cls.instances[layer].syn = _SpikeTensor(init_flag=False)
                cls.instances[layer].mem = _SpikeTensor(init_flag=False)


# 其实就是没有syn的LIF等于CustomLIF，此处只是为了初始化方便，保留syn参数
class CustomFakeSynaptic(CustomSynapticLIF):

    def __init__(
            self,
            name="CustomSynaptic",
            **kwargs
    ):
        super(CustomFakeSynaptic, self).__init__(
            name=name,
            **kwargs
        )

    def forward(self, input_, syn=False, mem=False):
        if self.record_forward_time:
            t_start_all = time.time()
            t_start = time.time()

        if not self.init_hidden:
            assert syn.shape==mem.shape==input_.shape, "When `init_hidden=False`, Synaptic expects syn, mem and input_ to have the same shape."

            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(mem.size(0), mem)
                else:
                    new_spk = self.fire(mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = self.states["spk"].clone().detach()
            if self.record_forward_time:
                self.time_stored["fire_reset"].append(time.time() - t_start)
                t_start = time.time()

            new_mem = self.dcy_mem * mem + input_
            # # new_syn, new_mem = self._build_state_function(input_, syn, mem)
            # new_syn = self.dcy_syn * syn + input_
            # if self.stork_like:
            #     # 使用上一时刻的syn来计算mem的值
            #     new_mem = (self.dcy_mem * mem + self.scl_mem * syn) * (1.0 - self.reset)
            # else:
            #     # 使用更新后的syn来计算mem的值
            #     new_mem = (self.dcy_mem * mem + self.scl_mem * new_syn) * (1.0 - self.reset)
            if self.record_forward_time:
                self.time_stored["dynamic"].append(time.time() - t_start)
                t_start = time.time()

            if self.state_quant:
                # new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.states["spk"] = spk
            self.states["mem"] = new_mem
            # self.states["syn"] = new_syn
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])
            if self.record_forward_time:
                self.time_stored["to_end"].append(time.time() - t_start)
                self.time_stored["1_step_in_LIF"].append(time.time() - t_start_all)

            if self.output:
                return spk, 0, new_mem
            else:
                return spk

        # intended for truncated-BPTT where instance variables are hidden states
        if self.init_hidden:
            self._synaptic_forward_cases(mem, syn)

            if self.stork_like:
                if self.inhibition:
                    new_spk = self.fire_inhibition(self.mem.size(0), self.mem)
                else:
                    new_spk = self.fire(self.mem)
                self.reset = new_spk.clone().detach()
            else:
                self.reset = self.spk.clone().detach()

            new_mem = self.dcy_mem * self.mem + input_
            # # new_syn, new_mem = self._build_state_function_hidden(input_)
            # new_syn = self.dcy_syn * self.syn + input_
            # if self.stork_like:
            #     new_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
            # else:
            #     new_mem = (self.dcy_mem * self.mem + self.scl_mem * new_syn) * (1 - self.reset)

            if self.state_quant:
                # new_syn = self.state_quant(new_syn)
                new_mem = self.state_quant(new_mem)

            if not self.stork_like:
                if self.inhibition:
                    spk = self.fire_inhibition(self.mem.size(0), new_mem)
                else:
                    spk = self.fire(new_mem)
            else:
                spk = new_spk

            if self.dropout is not None:
                spk = self.dropout(spk)
            self.spk = self.states["spk"] = spk
            # self.syn = self.states["syn"] = new_syn
            self.mem = self.states["mem"] = new_mem
            self.states["inp"] = input_
            for key in self.store_state_sequences:
                self.stored_sequences_[key].append(self.states[key])

            if self.output:
                return self.spk, self.syn, self.mem
            else:
                return self.spk

    # 还没改完
    def _base_state_function(self, input_, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return base_fn_syn, base_fn_mem

    # 还没改完
    def _base_state_reset_zero(self, input_, syn, mem):
        base_fn_syn = self.dcy_syn * syn + input_
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
        else:
            # 使用更新后的syn来计算mem的值
            base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
        return 0, base_fn_mem

    # 还没改完
    def _build_state_function(self, input_, syn, mem):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function(input_, syn, mem),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn, base_fn_mem = self._base_state_function(input_, syn, mem)
            state_fn = tuple(
                map(
                    lambda x, y: x - self.reset * y,
                    (base_fn_syn, base_fn_mem),
                    # 这个地方和snn torch不同，发放时保留突触状态
                    (0, base_fn_mem),
                )
            )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function(input_, syn, mem)
        else:
            raise ValueError("Invalid reset mechanism")
        return state_fn

    # 还没改完
    def _base_state_function_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return base_fn_syn, base_fn_mem

    # 还没改完
    def _base_state_reset_zero_hidden(self, input_):
        base_fn_syn = (
                self.dcy_syn * self.syn
                + input_
        )
        if self.stork_like:
            # 使用上一时刻的syn来计算mem的值
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * self.syn
            )
        else:
            base_fn_mem = (
                    self.dcy_mem * self.mem
                    + self.scl_mem * base_fn_syn
            )
        return 0, base_fn_mem

    # 还没改完
    def _build_state_function_hidden(self, input_):
        if self.reset_mechanism_val == 0:  # reset by subtraction
            state_fn = tuple(
                map(
                    lambda x, y: x - y,
                    self._base_state_function_hidden(input_),
                    (0, self.reset * self.threshold),
                )
            )
        elif self.reset_mechanism_val == 1:  # reset to zero
            base_fn_syn = self.dcy_syn * self.syn + input_
            if self.stork_like:
                # 使用上一时刻的syn来计算mem的值
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
            else:
                base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1 - self.reset)
            return base_fn_syn, base_fn_mem
            # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
            # state_fn = (base_fn_syn, base_fn_mem-(self.reset * base_fn_mem))
            # state_fn = tuple(
            #     map(
            #         lambda x, y: x - self.reset * y,
            #         (base_fn_syn, base_fn_mem),
            #         # 这个地方和snn torch不同，发放时保留突触状态
            #         (0, base_fn_mem),
            #     )
            # )
        elif self.reset_mechanism_val == 2:  # no reset, pure integration
            state_fn = self._base_state_function_hidden(input_)
        else:
            raise ValueError("Invalid reset mechanism")
        return state_fn

    @classmethod
    def detach_hidden(cls):
        """Returns the hidden states, detached from the current graph.
        Intended for use in truncated backpropagation through time where
        hidden state variables are instance variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn.detach_()
                cls.instances[layer].mem.detach_()

    @classmethod
    def reset_hidden(cls):
        """Used to clear hidden state variables to zero.
        Intended for use where hidden state variables are instance
        variables."""

        for layer in range(len(cls.instances)):
            if isinstance(cls.instances[layer], CustomSynaptic):
                cls.instances[layer].syn = _SpikeTensor(init_flag=False)
                cls.instances[layer].mem = _SpikeTensor(init_flag=False)




#
# class CustomLI_storkStyle(CustomSynapticLIF):
#
#
#     def __init__(
#             self,
#             # tau_syn,
#             # learn_timescales_syn=True,
#             # stork_like=False,
#             name="CustomLI",
#             **kwargs,
#     ):
#     # def __init__(
#     #         self,
#     #         # time_step,
#     #         # shape,
#     #         # tau_mem,
#     #         tau_syn,
#     #         ## threshold=1.0,
#     #         # spike_grad=None,
#     #         # surrogate_disable=False,
#     #         # init_hidden=False,
#     #         # inhibition=False,
#     #         learn_timescales_syn=True,
#     #         # learn_timescales_mem=True,
#     #         ## learn_threshold=False,
#     #         # reset_mechanism="subtract",
#     #         # state_quant=False,
#     #         # output=False,
#     #         # dtype=torch.float32,
#     #         # regs=None,
#     #         stork_like=False,
#     #         # name="CustomSynaptic",
#     #         # batch_size=1,
#     # ):
#         # super(CustomLI, self).__init__(
#         #     time_step=time_step,
#         #     shape=shape,
#         #     tau_mem=tau_mem,
#         #     threshold=99999,
#         #     spike_grad=spike_grad,
#         #     surrogate_disable=surrogate_disable,
#         #     init_hidden=init_hidden,
#         #     inhibition=inhibition,
#         #     learn_timescales_mem=learn_timescales_mem,
#         #     learn_threshold=False,
#         #     reset_mechanism=reset_mechanism,
#         #     state_quant=state_quant,
#         #     output=output,
#         #     dtype=dtype,
#         #     regs=regs,
#         #     name=name,
#         #     batch_size=batch_size,
#         # )
#         super(CustomLI_storkStyle, self).__init__(
#             name=name,
#             **kwargs
#         )
#         # self.store_state_sequences = ["syn", "mem"]
#         self.store_state_sequences = ["mem"]
#         self.threshold = None
#         self.learn_threshold = False
#         # self.learn_timescales_syn = learn_timescales_syn
#         # self.stork_like = stork_like
#
#         if self.init_hidden:
#             self.syn, self.mem = self.init_synaptic()
#
#     def forward(self, input_, syn=False, mem=False):
#         if self.record_forward_time:
#             t_start = time.time()  # time clock
#         if mem is False and(hasattr(self.mem, "init_flag") or input_.shape!=self.mem.shape):  # init_hidden case
#                 self.syn, self.mem = _SpikeTorchConv(
#                     self.syn, self.mem, input_=input_
#                 )
#
#
#         # intended for truncated-BPTT where instance variables are hidden
#         # states
#         if self.init_hidden:
#             new_syn = self.dcy_syn * self.syn + input_
#             if self.stork_like:
#                 # 使用上一时刻的syn来计算mem的值
#                 new_mem = self.dcy_mem * self.mem + self.scl_mem * self.syn
#             else:
#                 new_mem = self.dcy_mem * self.mem + self.scl_mem * new_syn
#
#             self.syn = new_syn
#             self.mem = new_mem
#
#             self.states["mem"] = new_mem
#             self.states["syn"] = new_syn
#             for key in self.store_state_sequences:
#                 self.stored_sequences_[key].append(self.states[key])
#             if self.record_forward_time:
#                 self.forward_time.append(time.time() - t_start)
#             return None, new_syn.to(self.dtype), new_mem.to(self.dtype)
#
#     def _base_state_function(self, input_, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero(self, input_, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return 0, base_fn_mem
#
#     def _build_state_function(self, input_, syn, mem):
#         if self.reset_mechanism_val == 1:  # reset to zero
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - self.reset * y,
#                     self._base_state_function(input_, syn, mem),
#                     self._base_state_reset_zero(input_, syn, mem),
#                 )
#             )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function(input_, syn, mem)
#         else:
#             raise ValueError("Invalid reset mechanism")
#         return state_fn
#
#     def _base_state_function_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return 0, base_fn_mem
#
#     def _build_state_function_hidden(self, input_):
#         if self.reset_mechanism_val == 1:  # reset to zero
#             base_fn_syn = self.dcy_syn * self.syn + input_
#             if self.stork_like:
#                 # 使用上一时刻的syn来计算mem的值
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1-self.reset)
#             else:
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1-self.reset)
#             state_fn = (base_fn_syn, base_fn_mem)
#             # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
#             # state_fn = tuple(
#             #     map(
#             #         lambda x, y: x - self.reset * y,
#             #         (base_fn_syn, base_fn_mem),
#             #         self._base_state_reset_zero_hidden(input_),
#             #     )
#             # )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function_hidden(input_)
#         else:
#             raise ValueError("Invalid reset mechanism")
#         return state_fn
#
#
#     def _synaptic_forward_cases(self, mem, syn):
#         if mem is not False or syn is not False:
#             raise TypeError(
#                 "When `init_hidden=True`, Synaptic expects 1 input argument."
#             )
#
#     @classmethod
#     def detach_hidden(cls):
#         """Returns the hidden states, detached from the current graph.
#         Intended for use in truncated backpropagation through time where
#         hidden state variables are instance variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomSynaptic):
#                 cls.instances[layer].syn.detach_()
#                 cls.instances[layer].mem.detach_()
#
#     @classmethod
#     def reset_hidden(cls):
#         """Used to clear hidden state variables to zero.
#         Intended for use where hidden state variables are instance
#         variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomSynaptic):
#                 cls.instances[layer].syn = _SpikeTensor(init_flag=False)
#                 cls.instances[layer].mem = _SpikeTensor(init_flag=False)
#
# class CustomSynaptic_storkStyle(CustomSynapticLIF):
#
#     def __init__(
#             self,
#             # tau_syn,
#             # learn_timescales_syn=True,
#             # stork_like=False,
#             name="CustomSynaptic",
#             **kwargs
#     ):
#         # def __init__(
#         #         self,
#         #         # time_step,
#         #         # shape,
#         #         # tau_mem,
#         #         tau_syn,
#         #         # threshold=1.0,
#         #         # spike_grad=None,
#         #         # surrogate_disable=False,
#         #         # init_hidden=False,
#         #         # inhibition=False,
#         #         learn_timescales_syn=True,
#         #         # learn_timescales_mem=True,
#         #         # learn_threshold=False,
#         #         # reset_mechanism="subtract",
#         #         # state_quant=False,
#         #         # output=False,
#         #         # dtype=torch.float32,
#         #         # regs=None,
#         #         stork_like=False,
#         #         # name="CustomSynaptic",
#         #         # batch_size=1,
#         # ):
#         # super(CustomSynaptic, self).__init__(
#         #     time_step=time_step,
#         #     shape=shape,
#         #     tau_mem=tau_mem,
#         #     threshold=threshold,
#         #     spike_grad=spike_grad,
#         #     surrogate_disable=surrogate_disable,
#         #     init_hidden=init_hidden,
#         #     inhibition=inhibition,
#         #     learn_timescales_mem=learn_timescales_mem,
#         #     learn_threshold=learn_threshold,
#         #     reset_mechanism=reset_mechanism,
#         #     state_quant=state_quant,
#         #     output=output,
#         #     dtype=dtype,
#         #     regs=regs,
#         #     name=name,
#         #     batch_size=batch_size,
#         # )
#         super(CustomSynaptic_storkStyle, self).__init__(
#             name=name,
#             **kwargs
#         )
#         # self.learn_timescales_syn = learn_timescales_syn
#         # self.stork_like = stork_like
#         #
#         # self._syn_register_buffer(tau_syn, learn_timescales_syn)
#
#         if self.init_hidden:
#             self.spk, self.syn, self.mem = self.init_rsynaptic()
#
#     def forward(self, input_, syn=False, mem=False):
#         if self.record_forward_time:
#             t_start = time.time()  # time clock
#         if input_.shape != self.mem.shape:
#             self.spk, self.syn, self.mem = _SpikeTorchConv(
#                 self.spk, self.syn, self.mem, input_=input_
#             )
#
#         # intended for truncated-BPTT where instance variables are hidden states
#         if self.init_hidden:
#             spk, self.reset = self.fire(self.mem)
#
#             if self.record_forward_time:
#                 self.forward_time_detail_setp2.append(time.time() - t_start2)  # 获取fire&reset时间
#                 t_start2 = time.time()  # time clock
#
#             # new_syn, new_mem = self._build_state_function_hidden(input_)
#             new_syn = self.dcy_syn * self.syn + input_
#             if self.stork_like:
#                 new_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
#             else:
#                 new_mem = (self.dcy_mem * self.mem + self.scl_mem * new_syn) * (1 - self.reset)
#             if self.record_forward_time:
#                 self.forward_time_detail_setp3.append(time.time() - t_start2)  # 电位更新时间
#                 t_start2 = time.time()  # time clock
#
#             if self.dropout is not None:
#                 spk = self.dropout(spk)
#             self.spk = self.states["spk"] = spk
#             self.syn = self.states["mem"] = new_syn
#             self.mem = self.states["syn"] = new_mem
#             for key in self.store_state_sequences:
#                 self.stored_sequences_[key].append(self.states[key])
#
#             if self.record_forward_time:
#                 self.forward_time.append(time.time() - t_start)
#                 self.forward_time_detail_setp5.append(time.time() - t_start2)  # 扫尾时间
#             if self.output:
#                 return self.spk, self.syn, self.mem
#             else:
#                 return self.spk
#
#     def fire(self, mem):
#
#         mem_shift = mem - self.threshold
#         spk = self.spike_grad(mem_shift)
#
#         rst = self.spk.detach()
#
#         return spk, rst
#
#     def _base_state_function(self, input_, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero(self, input_, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return 0, base_fn_mem
#
#     def _build_state_function(self, input_, syn, mem):
#         if self.reset_mechanism_val == 0:  # reset by subtraction
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - y,
#                     self._base_state_function(input_, syn, mem),
#                     (0, self.reset * self.threshold),
#                 )
#             )
#         elif self.reset_mechanism_val == 1:  # reset to zero
#             base_fn_syn, base_fn_mem = self._base_state_function(input_, syn, mem)
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - self.reset * y,
#                     (base_fn_syn, base_fn_mem),
#                     # 这个地方和snn torch不同，发放时保留突触状态
#                     (0, base_fn_mem),
#                 )
#             )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function(input_, syn, mem)
#         else:
#             raise ValueError("Invalid reset mechanism")
#         return state_fn
#
#     def _base_state_function_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return 0, base_fn_mem
#
#     def _build_state_function_hidden(self, input_):
#         if self.reset_mechanism_val == 0:  # reset by subtraction
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - y,
#                     self._base_state_function_hidden(input_),
#                     (0, self.reset * self.threshold),
#                 )
#             )
#         elif self.reset_mechanism_val == 1:  # reset to zero
#             base_fn_syn = self.dcy_syn * self.syn + input_
#             if self.stork_like:
#                 # 使用上一时刻的syn来计算mem的值
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
#             else:
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1 - self.reset)
#             return base_fn_syn, base_fn_mem
#             # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
#             # state_fn = (base_fn_syn, base_fn_mem-(self.reset * base_fn_mem))
#             # state_fn = tuple(
#             #     map(
#             #         lambda x, y: x - self.reset * y,
#             #         (base_fn_syn, base_fn_mem),
#             #         # 这个地方和snn torch不同，发放时保留突触状态
#             #         (0, base_fn_mem),
#             #     )
#             # )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function_hidden(input_)
#         else:
#             raise ValueError("Invalid reset mechanism")
#         return state_fn
#
#     def _synaptic_forward_cases(self, mem, syn):
#         if mem is not False or syn is not False:
#             raise TypeError(
#                 "When `init_hidden=True`, Synaptic expects 1 input argument."
#             )
#
#     @classmethod
#     def detach_hidden(cls):
#         """Returns the hidden states, detached from the current graph.
#         Intended for use in truncated backpropagation through time where
#         hidden state variables are instance variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomSynaptic):
#                 cls.instances[layer].syn.detach_()
#                 cls.instances[layer].mem.detach_()
#
#     @classmethod
#     def reset_hidden(cls):
#         """Used to clear hidden state variables to zero.
#         Intended for use where hidden state variables are instance
#         variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomSynaptic):
#                 cls.instances[layer].syn = _SpikeTensor(init_flag=False)
#                 cls.instances[layer].mem = _SpikeTensor(init_flag=False)
#
# class CustomRSynaptic_storkStyle(CustomSynapticLIF):
#
#     def __init__(
#         self,
#         # tau_syn,
#         V=1.0,
#         all_to_all=True,
#         recurrent_bias=False,
#         linear_features=None,
#         conv2d_channels=None,
#         kernel_size=None,
#         # learn_timescales_syn=True,
#         learn_recurrent=True,
#         # stork_like=False,
#         name="CustomRSynaptic",
#         **kwargs
#     ):
#     # def __init__(
#     #     self,
#     #     # time_step,
#     #     # shape,
#     #     # tau_mem,
#     #     tau_syn,
#     #     V=1.0,
#     #     all_to_all=True,
#     #     recurrent_bias=False,
#     #     linear_features=None,
#     #     conv2d_channels=None,
#     #     kernel_size=None,
#     #     # threshold=1.0,
#     #     # spike_grad=None,
#     #     # surrogate_disable=False,
#     #     # init_hidden=False,
#     #     # inhibition=False,
#     #     learn_timescales_syn=True,
#     #     # learn_timescales_mem=True,
#     #     # learn_threshold=False,
#     #     learn_recurrent=True,
#     #     # reset_mechanism="subtract",
#     #     # state_quant=False,
#     #     # output=False,
#     #     # dtype=torch.float32,
#     #     # regs=None,
#     #     stork_like=False,
#     #     # name="CustomRSynaptic",
#     #     # batch_size=1,
#     # ):
#         # super(CustomRSynaptic, self).__init__(
#         #     time_step=time_step,
#         #     shape=shape,
#         #     tau_mem=tau_mem,
#         #     threshold=threshold,
#         #     spike_grad=spike_grad,
#         #     surrogate_disable=surrogate_disable,
#         #     init_hidden=init_hidden,
#         #     inhibition=inhibition,
#         #     learn_timescales_mem=learn_timescales_mem,
#         #     learn_threshold=learn_threshold,
#         #     reset_mechanism=reset_mechanism,
#         #     state_quant=state_quant,
#         #     output=output,
#         #     dtype=dtype,
#         #     regs=regs,
#         #     name=name,
#         #     batch_size=batch_size,
#         # )
#         super(CustomRSynaptic_storkStyle, self).__init__(
#             name=name,
#             **kwargs
#         )
#         # self.learn_timescales_syn = learn_timescales_syn
#         # self.stork_like = stork_like
#
#         self.all_to_all = all_to_all
#         self.learn_recurrent = learn_recurrent
#         self.recurrent_bias = recurrent_bias
#
#         # linear params
#         self.linear_features = linear_features
#
#         # Conv2d params
#         self.kernel_size = kernel_size
#         self.conv2d_channels = conv2d_channels
#
#         # catch cases
#         self._rsynaptic_init_cases()
#
#         # initialize recurrent connections
#         if self.all_to_all:  # init all-all connections
#             self._init_recurrent_net()
#         else:  # initialize 1-1 connections
#             self._V_register_buffer(V, learn_recurrent)
#             self._init_recurrent_one_to_one()
#
#         if not learn_recurrent:
#             self._disable_recurrent_grad()
#
#         # self._syn_register_buffer(tau_syn, learn_timescales_syn)
#
#         if self.init_hidden:
#             self.spk, self.syn, self.mem = self.init_rsynaptic()
#
#     def forward(self, input_, spk=False, syn=False, mem=False):
#         if self.record_forward_time:
#             t_start = time.time()  # time clock
#         if mem is False and (hasattr(self.mem, "init_flag") or input_.shape!=self.mem.shape):  # init_hidden case
#                 self.spk, self.syn, self.mem = _SpikeTorchConv(
#                     self.spk, self.syn, self.mem, input_=input_
#                 )
#
#         # intended for truncated-BPTT where instance variables are hidden states
#         if self.init_hidden:
#             spk, self.reset = self.fire(self.mem)
#             if self.record_forward_time:
#                 self.forward_time_detail_setp2.append(time.time() - t_start2) # 获取reset时间
#                 t_start2 = time.time()  # time clock
#
#             # new_syn, new_mem = self._build_state_function_hidden(input_)
#             new_syn = self.dcy_syn * self.syn + input_ + self.recurrent(self.spk)
#             if self.stork_like:
#                 new_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1 - self.reset)
#             else:
#                 new_mem = (self.dcy_mem * self.mem + self.scl_mem * new_syn) * (1 - self.reset)
#             if self.record_forward_time:
#                 self.forward_time_detail_setp3.append(time.time() - t_start2) # 电位更新时间
#                 t_start2 = time.time()  # time clock
#
#             if self.dropout is not None:
#                 spk = self.dropout(spk)
#             self.spk = spk
#             self.syn = new_syn
#             self.mem = new_mem
#
#             self.states["spk"] = spk
#             self.states["mem"] = new_mem
#             self.states["syn"] = new_syn
#             for key in self.store_state_sequences:
#                 self.stored_sequences_[key].append(self.states[key])
#
#             if self.record_forward_time:
#                 self.forward_time.append(time.time() - t_start)
#                 self.forward_time_detail_setp5.append(time.time() - t_start2) # 扫尾时间
#             if self.output:
#                 return self.spk, self.syn, self.mem
#             else:
#                 return self.spk
#
#     def fire(self, mem):
#
#         mem_shift = mem - self.threshold
#         spk = self.spike_grad(mem_shift)
#
#         rst = self.spk.detach()
#
#         return spk, rst
#
#     def _init_recurrent_net(self):
#         if self.all_to_all:
#             if self.linear_features:
#                 self._init_recurrent_linear()
#             elif self.kernel_size is not None:
#                 self._init_recurrent_conv2d()
#         else:
#             self._init_recurrent_one_to_one()
#
#     def _init_recurrent_linear(self):
#         # self.recurrent = nn.Linear(self.linear_features,
#         #                            self.linear_features,
#         #                            bias=self.recurrent_bias,
#         #                            )
#         # self.recurrent = linear_reshape(self.linear_features,
#         #                            self.linear_features,
#         #                            out_channels=self.shape[0],
#         #                            bias=self.recurrent_bias,
#         #                            )
#         self.recurrent = RepVGGLinearBlock1d(
#             self.linear_features,
#             self.linear_features,
#             out_channels=self.shape[0],
#             bias=self.recurrent_bias,
#             identity=False,
#                                    )
#
#     def _init_recurrent_conv2d(self):
#         self._init_padding()
#         self.recurrent = nn.Conv2d(
#             in_channels=self.conv2d_channels,
#             out_channels=self.conv2d_channels,
#             kernel_size=self.kernel_size,
#             padding=self.padding,
#             bias=self.recurrent_bias,
#         )
#
#     def _init_padding(self):
#         if type(self.kernel_size) is int:
#             self.padding = self.kernel_size // 2, self.kernel_size // 2
#         else:
#             self.padding = self.kernel_size[0] // 2, self.kernel_size[1] // 2
#
#     def _init_recurrent_one_to_one(self):
#         self.recurrent = RecurrentOneToOne(self.V)
#
#     def _disable_recurrent_grad(self):
#         for param in self.recurrent.parameters():
#             param.requires_grad = False
#
#     def _base_state_function(self, input_, spk, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_ + self.recurrent(spk)
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero(self, input_, spk, syn, mem):
#         base_fn_syn = self.dcy_syn * syn + input_ + self.recurrent(spk)
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * syn
#         else:
#             # 使用更新后的syn来计算mem的值
#             base_fn_mem = self.dcy_mem * mem + self.scl_mem * base_fn_syn
#         return 0, base_fn_mem
#
#     def _build_state_function(self, input_, spk, syn, mem):
#         if self.reset_mechanism_val == 0:  # reset by subtraction
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - y,
#                     self._base_state_function(input_, spk, syn, mem),
#                     (0, self.reset * self.threshold),
#                 )
#             )
#         elif self.reset_mechanism_val == 1:  # reset to zero
#             base_fn_syn, base_fn_mem = self._base_state_function(input_, spk, syn, mem)
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - self.reset * y,
#                     (base_fn_syn, base_fn_mem),
#                     # 这个地方和snn torch不同，发放时保留突触状态
#                     (0, base_fn_mem),
#                 )
#             )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function(input_, spk, syn, mem)
#         return state_fn
#
#     def _base_state_function_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#                 + self.recurrent(self.spk)
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return base_fn_syn, base_fn_mem
#
#     def _base_state_reset_zero_hidden(self, input_):
#         base_fn_syn = (
#                 self.dcy_syn * self.syn
#                 + input_
#                 + self.recurrent(self.spk)
#         )
#         if self.stork_like:
#             # 使用上一时刻的syn来计算mem的值
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * self.syn
#             )
#         else:
#             base_fn_mem = (
#                     self.dcy_mem * self.mem
#                     + self.scl_mem * base_fn_syn
#             )
#         return 0, base_fn_mem
#
#     def _build_state_function_hidden(self, input_):
#         if self.reset_mechanism_val == 0:  # reset by subtraction
#             state_fn = tuple(
#                 map(
#                     lambda x, y: x - y,
#                     self._base_state_function_hidden(input_),
#                     (0, self.reset * self.threshold),
#                 )
#             )
#         elif self.reset_mechanism_val == 1:  # reset to zero
#             base_fn_syn = self.dcy_syn * self.syn + input_ + self.recurrent(self.spk)
#             if self.stork_like:
#                 # 使用上一时刻的syn来计算mem的值
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * self.syn) * (1-self.reset)
#             else:
#                 base_fn_mem = (self.dcy_mem * self.mem + self.scl_mem * base_fn_syn) * (1-self.reset)
#             state_fn = (base_fn_syn, base_fn_mem)
#             # base_fn_syn, base_fn_mem=self._base_state_function_hidden(input_)
#             # state_fn = (base_fn_syn, base_fn_mem-(self.reset*base_fn_mem))
#             # state_fn = tuple(
#             #     map(
#             #         lambda x, y: x - self.reset * y,
#             #         (base_fn_syn, base_fn_mem),
#             #         # 这个地方和snn torch不同，发放时保留突触状态
#             #         (0, base_fn_mem),
#             #     )
#             # )
#         elif self.reset_mechanism_val == 2:  # no reset, pure integration
#             state_fn = self._base_state_function_hidden(input_)
#         return state_fn
#
#     def _rsynaptic_forward_cases(self, spk, mem, syn):
#         if mem is not False or syn is not False or spk is not False:
#             raise TypeError(
#                 "When `init_hidden=True`, RSynaptic expects 1 input argument."
#             )
#
#     def _rsynaptic_init_cases(self):
#         all_to_all_bool = bool(self.all_to_all)
#         linear_features_bool = self.linear_features
#         conv2d_channels_bool = bool(self.conv2d_channels)
#         kernel_size_bool = bool(self.kernel_size)
#
#         if all_to_all_bool:
#             if not (linear_features_bool):
#                 if not (conv2d_channels_bool or kernel_size_bool):
#                     raise TypeError(
#                         "When `all_to_all=True`, RSynaptic requires either "
#                         "`linear_features` or (`conv2d_channels` and "
#                         "`kernel_size`) to be specified. The shape should "
#                         "match the shape of the output spike of the layer."
#                     )
#                 elif conv2d_channels_bool ^ kernel_size_bool:
#                     raise TypeError(
#                         "`conv2d_channels` and `kernel_size` must both be "
#                         "specified. The shape of `conv2d_channels` should "
#                         "match the shape of the output spikes."
#                     )
#             elif (linear_features_bool and kernel_size_bool) or (
#                 linear_features_bool and conv2d_channels_bool
#             ):
#                 raise TypeError(
#                     "`linear_features` cannot be specified at the same time "
#                     "as `conv2d_channels` or `kernel_size`. A linear layer "
#                     "and conv2d layer cannot both be specified at the same "
#                     "time."
#                 )
#         else:
#             if (
#                 linear_features_bool
#                 or conv2d_channels_bool
#                 or kernel_size_bool
#             ):
#                 raise TypeError(
#                     "When `all_to_all`=False, none of `linear_features`, "
#                     "`conv2d_channels`, or `kernel_size` should be specified. "
#                     "The weight `V` is used instead."
#                 )
#
#     @classmethod
#     def detach_hidden(cls):
#         """Returns the hidden states, detached from the current graph.
#         Intended for use in truncated backpropagation through time where
#         hidden state variables are instance variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomRSynaptic):
#                 cls.instances[layer].syn.detach_()
#                 cls.instances[layer].mem.detach_()
#
#     @classmethod
#     def reset_hidden(cls):
#         """Used to clear hidden state variables to zero.
#         Intended for use where hidden state variables are instance
#         variables."""
#
#         for layer in range(len(cls.instances)):
#             if isinstance(cls.instances[layer], CustomRSynaptic):
#                 cls.instances[layer].syn = _SpikeTensor(init_flag=False)
#                 cls.instances[layer].mem = _SpikeTensor(init_flag=False)
#
#











# Recurrent one-to-one connection
class RecurrentOneToOne(nn.Module):
    def __init__(self, V):
        super(RecurrentOneToOne, self).__init__()
        self.V = V

    def forward(self, x):
        return x * self.V  # element-wise or global multiplication








# Surrogate gradient functions
class SuperSpike(torch.autograd.Function):
    """
    Autograd SuperSpike nonlinearity implementation.

    The steepness parameter beta can be accessed via the static member
    self.beta.
    """

    beta = 20

    @staticmethod
    def forward(ctx, input):
        """
        In the forward pass we receive a Tensor containing the input and return
        a Tensor containing the step function output. ctx is the context object
        that is used to stash information for backward pass computations.
        """
        ctx.save_for_backward(input)
        out = torch.zeros_like(input)
        out[input > 0] = 1
        return out

    @staticmethod
    def backward(ctx, grad_output):
        """
        In the backward pass we receive a Tensor containing the gradient of the
        loss with respect to the output, and we compute the surrogate gradient
        of the loss with respect to the input. Here we assume the standardized
        negative part of a fast sigmoid as this was done in Zenke & Ganguli
        (2018).
        """
        (input,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = grad_input / (SuperSpike.beta * torch.abs(input) + 1) ** 2
        return grad



# Activity regularizers
class ActivityRegularizer:
    """Abstract base class for activity regularizers."""

    def __init__(self, strength=1.0, threshold=0.0, dims=-1):
        """Constructor

        Args:
            strength (float, optional): Regularizer strengh. Defaults to 1.0.
            threshold (float, optional): Upper threshold (in number of spikes, not firing rate). Defaults to 0.0.
            dims (int, optional): The dimensions to average spikes/activity excluding time dimension.
                                  Defaults to -1, which supports fully connected networks and 1D-Conv nets.
                                  For 2D-Conv nets, set to dims=(-2,-1) or dims=(3,4) (equivalent).

                                  To implement a per-neuron regularizer, set dims=False.
        """

        self.strength = float(strength)
        self.threshold = torch.tensor(threshold)
        self.dims = dims

        # Assert that dimensions is either False, int, tuple or list
        if self.dims:
            assert isinstance(self.dims, (int, tuple, list))

    def __call__(self, group):
        """Expects input with (batch x time x units)"""
        act = group.get_state_sequence('spk')  # get output
        cnt = torch.sum(act, dim=1)  # get spikecount

        # if population-level regularizer, calculate mean across defined dims
        if self.dims:
            cnt = torch.mean(cnt, dim=self.dims)

        return self.calc_regloss(cnt)

    def calc_regloss(self, cnt):
        """
        Args: cnt:    Spikecount
        """
        threshold = self.threshold.to(cnt.device)
        reg = cnt - threshold
        reg_loss = self.strength * torch.mean(torch.square(reg))
        return reg_loss


class ActivityRegularizerL1(ActivityRegularizer):
    """Penalizes activity above and below threshold"""

    def calc_regloss(self, cnt):
        threshold = self.threshold.to(cnt.device)
        reg = cnt - threshold
        reg_loss = self.strength * torch.mean(torch.abs(reg))
        return reg_loss


class ActivityUpperBoundL1(ActivityRegularizer):
    """Provides an upper bound L1 regularizer on the spike count"""

    def calc_regloss(self, cnt):
        threshold = self.threshold.to(cnt.device)
        reg = torch.relu(cnt - threshold)
        reg_loss = self.strength * torch.mean(torch.abs(reg))
        return reg_loss


class ActivityLowerBoundL1(ActivityRegularizer):
    """Provides a lower bound L1 regularizer on the spike count"""

    def calc_regloss(self, cnt):
        threshold = self.threshold.to(cnt.device)
        reg = torch.relu(-(cnt - threshold))
        reg_loss = self.strength * torch.mean(torch.abs(reg))
        return reg_loss


class ActivityUpperBoundL2(ActivityRegularizer):
    """Provides an upper bound L2 regularizer on the spike count"""

    def calc_regloss(self, cnt):
        threshold = self.threshold.to(cnt.device)
        reg = torch.relu(cnt - threshold)
        reg_loss = self.strength * torch.mean(torch.square(reg))
        return reg_loss


class ActivityLowerBoundL2(ActivityRegularizer):
    """Provides a lower bound L2 regularizer on the spike count"""

    def calc_regloss(self, cnt):
        threshold = self.threshold.to(cnt.device)
        reg = torch.relu(-(cnt - threshold))
        reg_loss = self.strength * torch.mean(torch.square(reg))
        return reg_loss

# Weight regularizers
class WeightL2Regularizer:
    """A mean square target rate regularizer"""

    def __init__(self, strength=1.0):
        """Constructor

        Args:
            strength: regularizer strengh
        """
        self.strength = float(strength)

    def __call__(self, w):
        """Expects input with weights (channels x stuff)"""
        return self.strength * torch.mean(w**2)


class WeightL1Regularizer:
    """A mean square target rate regularizer"""

    def __init__(self, strength=1.0):
        """Constructor

        Args:
            strength: regularizer strengh
        """
        self.strength = float(strength)

    def __call__(self, w):
        """Expects input with weights (channels x stuff)"""
        return self.strength * torch.mean(torch.abs(w))





