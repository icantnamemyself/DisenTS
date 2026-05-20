from typing import Tuple
import torch
import numpy as np
import torch.nn as nn
from . import Informer, CARD, Transformer, DLinear, TimeMixer, PatchTST, ConvTimeNet, SparseTSF, iTransformer, \
    TimesNet
from torch.nn import MultiheadAttention, Transformer
from utils.revIn import RevIN
import copy
import torch.nn.functional as F


class Gate(nn.Module):
    def __init__(self, seq_len, hidden_dim, disen_times, dropout=0.1):
        super(Gate, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(seq_len, hidden_dim)
        self.cross_attn = MultiheadAttention(hidden_dim, 8, dropout, batch_first=True)
        self.channel_attn = MultiheadAttention(hidden_dim, 8, dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_dim, disen_times)

    def forward(self, x, forecaster_rep):
        x = self.input_proj(x)
        # x = self.norm1(x + self.channel_attn(x, x, x)[0])
        x = x.reshape(-1, self.hidden_dim)
        x = self.norm2(x + self.cross_attn(x, forecaster_rep, forecaster_rep)[0])
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return self.output_proj(x)


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.in_c = configs.enc_in
        self.disen_times = configs.disen_times
        self.similar_weight = configs.similar_weight
        self.sample_num = configs.sample_num
        self.revin = RevIN(self.in_c, affine=False)
        self.is_revin = configs.is_RevIN
        self._build_model()
        self.d_gate = configs.d_gate

        self.gate = Gate(self.seq_len, self.d_gate, self.disen_times, self.configs.dropout)

        # params
        self.forecaster_project = nn.Sequential(
            nn.Linear(self.seq_len * self.pred_len // 16, 4 * self.d_gate),
            nn.ReLU(),
            nn.Linear(4 * self.d_gate, self.d_gate)
        )

        self.equivalent_linear_weights = nn.Parameter(torch.randn(self.disen_times, self.seq_len * self.pred_len),
                                                      requires_grad=False)
        self._init_linear_weights()
        self.ce = nn.CrossEntropyLoss(reduction='mean')

    def _build_model(self):
        model_dict = {
            'Transformer': Transformer,
            'Informer': Informer,
            'DLinear': DLinear,
            'PatchTST': PatchTST,
            'ConvTimeNet': ConvTimeNet,
            'SparseTSF': SparseTSF,
            'iTransformer': iTransformer,
            'CARD': CARD,
            'TimesNet': TimesNet,
            'TimeMixer': TimeMixer,
        }
        config_model = copy.deepcopy(self.configs)
        self.model = nn.ModuleList([model_dict[self.configs.disen_backbone].Model(config_model).float() for _ in
                                    range(self.disen_times)])

    @torch.no_grad()
    def _init_linear_weights(self):
        device = torch.device('cuda:{}'.format(self.configs.gpu))
        self.init = False
        if self.configs.disen_backbone in ['DLinear', 'PatchTST', 'SparseTSF', 'ConvTimeNet']:
            for i in range(self.disen_times):
                foo_series = torch.randn(64, self.seq_len, 1)
                model = self.model[i]
                foo_pred = model(foo_series).squeeze(-1)
                linear_weight = torch.linalg.pinv(foo_series[:, :, 0]).matmul(foo_pred).to(device)
                self.equivalent_linear_weights[i] = linear_weight.detach().view(-1)
        else:
            pass

    def forward(self, *inputs):
        x, x_mark, dec_inp, y_mark = inputs
        pred_len = self.pred_len
        in_c = self.in_c
        if self.is_revin:
            x = self.revin(x, 'norm')
        bs = x.shape[0]
        x = x.permute(0, 2, 1)
        forecaster_state = self.equivalent_linear_weights.reshape(self.equivalent_linear_weights.shape[0], self.seq_len, self.pred_len)
        forecaster_state_pool = F.avg_pool2d(forecaster_state.unsqueeze(1),kernel_size=4,stride=4).squeeze(1).reshape(self.equivalent_linear_weights.shape[0],-1)
        forecaster_rep = self.forecaster_project(forecaster_state_pool)
        # forecaster_rep = self.forecaster_project(self.equivalent_linear_weights)
        betas = torch.softmax(self.gate(x, forecaster_rep), dim=-1)
        x4weight = x.unsqueeze(-1).reshape(bs * in_c, self.seq_len, 1)
        x = x.permute(0, 2, 1)
        pred_final = torch.zeros(bs, in_c, pred_len).to(x.device)  # softmax
        self.equivalent_linear_weights_batch = []
        self.pred_per_backbone = []
        for i in range(self.disen_times):
            model = self.model[i]
            beta = betas[:, i].unsqueeze(-1).unsqueeze(-1)
            if self.configs.disen_backbone in ['DLinear', 'PatchTST', 'SparseTSF', 'ConvTimeNet']:
                pred_model = model(x)[:, -pred_len:, :]
            else:
                pred_model = model(x, x_mark, dec_inp, y_mark)[:, -pred_len:, :]
            pred_model = pred_model.permute(0, 2, 1).reshape(bs * in_c, pred_len, 1)
            pred4weight = pred_model
            index = self.topk_sample(bs * in_c, beta.view(-1))
            self.equivalent_linear_weights_batch.append(
                torch.linalg.pinv(x4weight[index, :, 0], atol=1e-2).matmul(pred4weight[index, :, 0]).view(-1))
            self.pred_per_backbone.append(pred_model)
            weighted_pred_model = beta * pred_model
            weighted_pred_model = weighted_pred_model.squeeze(-1).reshape(bs, in_c, pred_len)
            pred_final += weighted_pred_model
        pred_final = pred_final.permute(0, 2, 1)
        if self.is_revin:
            pred_final = self.revin(pred_final, 'denorm')
        return pred_final

    def similar_loss(self, t=2):
        self.normalized_linear_weights_batch = torch.nn.functional.normalize(
            torch.stack(self.equivalent_linear_weights_batch).view(self.disen_times, -1))
        dot_products = torch.matmul(self.normalized_linear_weights_batch,
                                    self.equivalent_linear_weights.T)
        label = torch.arange(self.disen_times, dtype=torch.long, device=dot_products.device)
        return self.ce(dot_products, label)


    def topk_sample(self, length, beta):
        k = min(length, self.sample_num)
        _, index = torch.topk(beta, k)
        return index


    @torch.no_grad()
    def update_linear_weights(self, beta=0.99):
        if self.init:
            for i in range(self.disen_times):
                self.equivalent_linear_weights[i] = beta * self.equivalent_linear_weights[i] + (1 - beta) * \
                                                    self.normalized_linear_weights_batch[i].detach()
        else:
            for i in range(self.disen_times):
                self.equivalent_linear_weights[i] = self.normalized_linear_weights_batch[i].detach()
            self.init = True

