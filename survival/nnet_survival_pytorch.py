#nnet_survival_pytorch.py
#
#Functions used in neural network survival model.
#To use in your program, either go the directory containing nnet_survival_pytorch.py and then start Python,
#or add that directory to Python path.
#
#Author: Michael Gensheimer, Stanford University, michael.gensheimer@gmail.com
#Tested with Python versions 3.10-3.11 and PyTorch version 2.2.0

import numpy as np
import torch

def make_surv_array(t,f,breaks):
  """Transforms censored survival data into vector format that can be used in Keras.
    Arguments
        t: Array of failure/censoring times.
        f: Censoring indicator. 1 if failed, 0 if censored.
        breaks: Locations of breaks between time intervals for discrete-time survival model (always includes 0)
    Returns
        Two-dimensional array of survival data, dimensions are number of individuals X number of time intervals*2
  """
  n_samples=t.shape[0]
  n_intervals=len(breaks)-1
  timegap = breaks[1:] - breaks[:-1]
  breaks_midpoint = breaks[:-1] + 0.5*timegap
  y_train = np.zeros((n_samples,n_intervals*2))
  for i in range(n_samples):
    if f[i]: #if failed (not censored)
      y_train[i,0:n_intervals] = 1.0*(t[i]>=breaks[1:]) #give credit for surviving each time interval where failure time >= upper limit
      if t[i]<breaks[-1]: #if failure time is greater than end of last time interval, no time interval will have failure marked
        y_train[i,n_intervals+np.where(t[i]<breaks[1:])[0][0]]=1 #mark failure at first bin where survival time < upper break-point
    else: #if censored
      y_train[i,0:n_intervals] = 1.0*(t[i]>=breaks_midpoint) #if censored and lived more than half-way through interval, give credit for surviving the interval.
  return y_train

def surv_likelihood(n_intervals):
	"""Create custom Pytorch loss function for neural network survival model. 
	Arguments
		n_intervals: the number of survival time intervals
	Returns
		Custom loss function
	"""
	def loss(y_pred, y_true):
		"""
		Arguments
			y_true: Tensor.
				First half of the values is 1 if individual survived that interval, 0 if not.
				Second half of the values is for individuals who failed, and is 1 for time interval during which failure occured, 0 for other intervals.
				See make_surv_array function.
			y_pred: Tensor, predicted survival probability (1-hazard probability) for each time interval.
		Returns
			Vector of losses for this minibatch.
		"""
		cens_uncens = 1. + y_true[:,0:n_intervals] * (y_pred-1.) #component for all individuals
		uncens = 1. - y_true[:,n_intervals:2*n_intervals] * y_pred #component for only uncensored individuals
		concatenated = torch.cat((cens_uncens, uncens), dim=-1)
		clipped = torch.clamp(concatenated, min=torch.finfo(concatenated.dtype).eps)
		neg_log = -torch.log(clipped)
		return torch.sum(neg_log)
	return loss

def nnet_pred_surv(y_pred, breaks, fu_time):
	"""
	Predicted survival probability from Nnet-survival model
	Inputs are Numpy arrays.
	y_pred: Rectangular array, each individual's conditional probability of surviving each time interval
	breaks: Break-points for time intervals used for Nnet-survival model, starting with 0
	fu_time: Follow-up time point at which predictions are needed

	Returns: predicted survival probability for each individual at specified follow-up time
	"""
	y_pred=np.cumprod(y_pred, axis=1)
	pred_surv = []
	for i in range(y_pred.shape[0]):
		pred_surv.append(np.interp(fu_time,breaks[1:],y_pred[i,:]))
	return np.array(pred_surv)


def surv_likelihood_weighted(n_intervals, censored_weight=0.5, uncensored_weight=1.0):
	"""
    带权重的生存损失函数
    参数:
        censored_weight: 删失样本的权重（默认0.5）
        uncensored_weight: 非删失样本的权重（默认1.0）
    """

	def loss(y_pred, y_true):
		# 分离删失/非删失部分
		survived = y_true[:, :n_intervals]  # 所有样本的存活部分
		failed = y_true[:, n_intervals:]  # 仅非删失样本的失败部分

		# 识别哪些样本是非删失的
		is_uncensored = failed.sum(dim=1) > 0  # [B]

		# 计算基础损失
		cens_uncens = 1.0 + survived * (y_pred - 1.0)  # 存活部分（所有样本）
		uncens = 1.0 - failed * y_pred  # 失败部分（仅非删失）

		# 合并并取对数
		concatenated = torch.cat([cens_uncens, uncens], dim=-1)
		log_loss = -torch.log(torch.clamp(concatenated, min=1e-7))

		# 创建权重矩阵
		weights = torch.ones_like(log_loss)

		if is_uncensored.any():
			# 非删失样本：survived部分和failed部分都使用uncensored_weight
			weights[is_uncensored, :] = uncensored_weight

			# 删失样本：survived部分使用censored_weight，failed部分权重为0
			weights[~is_uncensored, :n_intervals] = censored_weight
			weights[~is_uncensored, n_intervals:] = 0.0  # 删失样本没有失败信息

		weighted_loss = log_loss * weights

		return weighted_loss.sum()

	return loss


