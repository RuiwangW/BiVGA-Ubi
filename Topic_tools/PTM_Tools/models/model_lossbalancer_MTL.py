import time
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer



class AutomaticWeightedLoss(nn.Module):
    """automatically weighted multi-task loss

    Parameters:
        num (int): Number of loss terms.
        x: multi-task loss
    Examples:
        loss1=1
        loss2=2
        awl = AutomaticWeightedLoss(2)
        loss_sum = awl(loss1, loss2)
    """
    def __init__(self, num=2):
        super(AutomaticWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, *x):
        loss_sum = 0
        for i, loss in enumerate(x):
            loss_sum += 0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2)
        return loss_sum
    


torch.manual_seed(0)
np.random.seed(0)
torch.backends.cudnn.deterministic = True
torch.autograd.set_detect_anomaly(True)
torch.backends.cudnn.benchmark = False

class MetaBalance(Optimizer):
    r"""Implements MetaBalance algorithm.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        relax factor: the hyper-parameter to control the magnitude proximity
        beta: the hyper-parameter to control the moving averages of magnitudes, set as 0.9 empirically

    """
    def __init__(self, params, relax_factor=0.7, beta=0.9):
        if not 0.0 <= relax_factor < 1.0:
            raise ValueError("Invalid relax factor: {}".format(relax_factor))
        if not 0.0 <= beta < 1.0:
            raise ValueError("Invalid beta: {}".format(beta))
        defaults = dict(relax_factor=relax_factor, beta=beta)
        super(MetaBalance, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, loss_array):#, closure=None
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """

        # loss = None
        # if closure is not None:
        #     with torch.enable_grad():
        #         loss = closure()

        self.balance_GradMagnitudes(loss_array)

        #return loss

    def balance_GradMagnitudes(self, loss_array):

      for loss_index, loss in enumerate(loss_array):
        loss.backward(retain_graph=True)
        for group in self.param_groups:
          for p in group['params']:

            if p.grad is None:
              print("breaking")
              break

            if p.grad.is_sparse:
              raise RuntimeError('MetaBalance does not support sparse gradients')

            state = self.state[p]

            # State initialization
            if len(state) == 0:
              for j, _ in enumerate(loss_array):
                if j == 0: p.norms = [torch.zeros(1).cuda()]
                else: p.norms.append(torch.zeros(1).cuda())

            # calculate moving averages of gradient magnitudes
            beta = group['beta']
            p.norms[loss_index] = (p.norms[loss_index]*beta) + ((1-beta)*torch.norm(p.grad))

            # narrow the magnitude gap between the main gradient and each auxilary gradient
            relax_factor = group['relax_factor']
            p.grad = (p.norms[0] * p.grad/ p.norms[loss_index]) * relax_factor + p.grad * (1.0 - relax_factor)

            if loss_index == 0:
              state['sum_gradient'] = torch.zeros_like(p.data)
              state['sum_gradient'] += p.grad
            else:
              state['sum_gradient'] += p.grad

            # have to empty p.grad, otherwise the gradient will be accumulated
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

            if loss_index==len(loss_array) - 1:

              p.grad = state['sum_gradient']




class DynamicMTLossBalancer:
    """
    Adaptive multitask loss balancing.
    Adjust task weights using the rates at which losses decrease and their ranges.
    """
    
    def __init__(self, loss_num: int, queue_size=200, device='cuda'):
        """
        Initialize the multitask loss balancer.
        
        Parameters:
            loss_num (int): Number of tasks.
            queue_size (int): Loss history length (default: 200).
            device (str): Compute device (default: 'cuda').
        """
        self.loss_num = loss_num
        self.queue_size = queue_size
        self.sub_queue_size = max(1, queue_size // 10)  # Shorter queue length
        self.device = device
        
        # Initialize the loss histories.
        self.loss_init = torch.zeros(loss_num, queue_size, device=device)
        self.loss_last = torch.zeros(loss_num, self.sub_queue_size, device=device)
        self.loss_last2 = torch.zeros(loss_num, self.sub_queue_size, device=device)
        
        # Track the current iteration.
        self.cur_step = torch.zeros(1, dtype=torch.long, device=device)
    
    def calc_mt_loss(self, loss_list: list[torch.Tensor]) -> torch.Tensor:
        """
        Calculate the dynamically weighted multitask loss.
        
        Parameters:
            loss_list (Tensor): Per-task losses with shape (loss_num,).
            
        Returns:
            Tensor: The weighted total loss.
        """

        loss_list = torch.stack(loss_list).to(self.device)

        # Handle the first iteration.
        if self.cur_step == 0:
            self._handle_initial_step(loss_list)
            return (loss_list / self.loss_init[:, 0]).mean()
        
        # Handle the second iteration.
        elif self.cur_step == 1:
            self._handle_second_step(loss_list)
            return (loss_list / self.loss_init[:, :2].mean(dim=-1)).mean()
        
        # Compute the loss for subsequent iterations.
        else:
            return self._calculate_weighted_loss(loss_list)
    
    def _handle_initial_step(self, loss_list: torch.Tensor):
        """Handle the initial iteration."""
        self.loss_init[:, 0] = loss_list.detach()
        self.loss_last2[:, 0] = loss_list.detach()
        self.cur_step += 1
    
    def _handle_second_step(self, loss_list: torch.Tensor):
        """Handle the second iteration."""
        self.loss_last[:, 0] = loss_list.detach()
        self.loss_init[:, 1] = loss_list.detach()
        self.cur_step += 1
    
    def _calculate_weighted_loss(self, loss_list: torch.Tensor) -> torch.Tensor:
        """Calculate the weighted loss for a regular iteration."""
        
        # Compute the average loss for each history window.
        init_idx = min(self.queue_size, self.cur_step)
        last_idx = min(self.sub_queue_size, self.cur_step - 1)
        cur_loss_init = self.loss_init[:, :init_idx].mean(dim=-1)
        cur_loss_last = self.loss_last[:, :last_idx].mean(dim=-1)
        cur_loss_last2 = self.loss_last2[:, :last_idx].mean(dim=-1)
        
        # Calculate weights from the rates at which losses decrease.
        w = F.softmax(cur_loss_last / cur_loss_last2, dim=-1).detach()
        
        # Compute the weighted loss.
        loss_t = (loss_list / cur_loss_init * w).sum()
        
        # Update the loss histories.
        self._update_queues(loss_list)
        
        return loss_t
    
    def _update_queues(self, loss_list: torch.Tensor):
        """Update the loss histories."""
        # Update the loss_init queue.
        cur_init_idx = self.cur_step.item() % self.queue_size
        self.loss_init[:, cur_init_idx] = loss_list.detach()
        
        # Update the loss_last and loss_last2 queues.
        cur_loss_last2_idx = (self.cur_step.item() - 1) % self.sub_queue_size
        prev_index = (cur_loss_last2_idx - 1) % self.sub_queue_size  # Wrap around in the circular queue.
        
        self.loss_last2[:, cur_loss_last2_idx] = self.loss_last[:, prev_index]
        self.loss_last[:, cur_loss_last2_idx] = loss_list.detach()
        
        # Advance the iteration counter.
        self.cur_step += 1