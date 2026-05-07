# ====================================================
# Developer: Chen Zixuan (CZX) - ID: 923106840601
# Module: Lorentz Manifold Core Utilities for HFM
# ====================================================
import torch
import torch.nn as nn

class LorentzManifold(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps
        # 我们采用标准负曲率 K=-1 (对应洛伦兹流形)

    def inner_product(self, u, v):
        """
        计算洛伦兹内积 <u, v>_L
        假设输入张量的最后一维是特征维，且第0个位置是时间维 (Time dimension)
        公式: -u_0*v_0 + u_1*v_1 + ... + u_n*v_n
        """
        res = u * v
        res[..., 0] = -res[..., 0]
        return torch.sum(res, dim=-1, keepdim=True)

    def origin(self, shape, device, dtype=torch.float32):
        """生成绝对原点 O = [1, 0, 0, ..., 0]"""
        o = torch.zeros(shape, device=device, dtype=dtype)
        o[..., 0] = 1.0
        return o

    def sq_dist(self, u, v):
        """计算黎曼距离的平方 (用于计算 Loss)"""
        prod = self.inner_product(u, v)
        # 理论上洛伦兹流形上 prod <= -1，clamp 防止精度问题导致 acosh 报错(NaN)
        theta = torch.clamp(-prod, min=1.0 + self.eps)
        return torch.acosh(theta) ** 2

    def proj_tangent(self, x, v):
        """将普通欧氏网络输出 v 投影到点 x 的切空间 (使得 <x, v_tangent>_L = 0)"""
        return v + self.inner_product(x, v) * x

    def exp_map_x(self, x, v):
        """
        局部指数映射 (用于流匹配的步进推演)
        将点 x 切空间上的速度 v 映射为流形上的下一个点
        """
        v_norm = torch.sqrt(torch.clamp(self.inner_product(v, v), min=self.eps))
        return torch.cosh(v_norm) * x + (torch.sinh(v_norm) / v_norm) * v

    # ---------------------------------------------------------
    # 以下为专供 Composer (组合器) 使用的桥接函数 (核心解耦逻辑)
    # ---------------------------------------------------------

    def log_map_O_to_euclidean(self, x):
        """
        降维打击：将流形上的点 x 拉回到原点切空间，并剥离时间维度。
        输出的纯欧氏特征可以直接喂给现有的 Composer (如岭回归)。
        """
        o = self.origin(x.shape, x.device, x.dtype)
        prod = self.inner_product(o, x)
        theta = torch.clamp(-prod, min=1.0 + self.eps)
        dist = torch.acosh(theta)
        
        # 计算切空间向量 v = x + <o, x>_L * o
        v = x + prod * o
        v_norm = torch.sqrt(torch.clamp(self.inner_product(v, v), min=self.eps))
        
        # log_O(x) 完整映射
        cond = (dist < self.eps)
        v_tangent = torch.where(cond, v, dist * (v / v_norm))
        
        # 剥离第0维 (时间维在原点切空间恒为0)，返回纯空间特征
        return v_tangent[..., 1:]

    def exp_map_O_from_euclidean(self, e):
        """
        升维回归：接收 Composer 输出的纯欧氏特征，补齐时间维度，
        并从原点投射回双曲流形 (用于最终算终点 Loss)。
        """
        # 在第0维前面补 0 (作为时间维的初始状态)
        zeros = torch.zeros((*e.shape[:-1], 1), device=e.device, dtype=e.dtype)
        v_tangent = torch.cat([zeros, e], dim=-1)
        
        o = self.origin(v_tangent.shape, v_tangent.device, v_tangent.dtype)
        e_norm = torch.sqrt(torch.clamp(self.inner_product(v_tangent, v_tangent), min=self.eps))
        
        return torch.cosh(e_norm) * o + (torch.sinh(e_norm) / e_norm) * v_tangent