import math

import torch
import torch.nn as nn

from propagation import AngularSpectrum

# タイル化のASMで(B*B)→(B+2w)*(B+2w)の出力を得るための高速化
class FastPropagationNear(nn.Module):

    def __init__(self, cfg, z, B, pitch_x, pitch_y):
        super().__init__()
        self.cfg = cfg
        self.z = float(z)
        self.B = B
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y
        # タイル化のためのパラメータを設定
        self.w = math.ceil(abs(z)*cfg.lambdas/(pitch_x*math.sqrt(4*pitch_x**2-cfg.lambdas**2)))
        tile_size = B + 2*self.w
        tile_cfg = cfg._replace(nx=tile_size, ny=tile_size)
        self.asm = AngularSpectrum(tile_cfg, z, pitch_x, pitch_y)


    def forward(self, field):
        n = self.cfg.nx
        k = n // self.B
        if field.shape[-2:] != (n, n):
            raise ValueError("Invalid field shape")
        if n % self.B != 0:
            raise ValueError("N must be divisible by B")

        Hbuffer = [None] * k
        output = None

        def write_output(block, row, column):
            row_start = max(row, self.w)
            row_end = min(row + block.shape[-2], n + self.w)
            column_start = max(column, self.w)
            column_end = min(column + block.shape[-1], n + self.w)
            if row_start < row_end and column_start < column_end:
                output[
                    row_start-self.w:row_end-self.w,
                    column_start-self.w:column_end-self.w,
                ] = block[
                    row_start-row:row_end-row,
                    column_start-column:column_end-column,
                ]

        for i in range(0, n, self.B):
            Vbuffer = None
            for j in range(0, n, self.B):
                tile = field[i:i+self.B, j:j+self.B]
                padded_tile = torch.zeros((self.B + 2*self.w, self.B + 2*self.w), dtype=tile.dtype, device=tile.device)
                padded_tile[self.w:self.w+self.B, self.w:self.w+self.B] = tile
                propagated_tile = self.asm(padded_tile)

                if output is None:
                    output = torch.empty((n, n), dtype=propagated_tile.dtype, device=propagated_tile.device)

                if j > 0:
                    propagated_tile[:, :self.w*2] += Vbuffer
                Vbuffer = propagated_tile[:, self.B:].clone()

                if i > 0:
                    propagated_tile[:self.w*2, :] += Hbuffer[j//self.B]
                Hbuffer[j//self.B] = propagated_tile[self.B:, :].clone()

                write_output(propagated_tile[:self.B, :self.B], i, j)

            write_output(propagated_tile[:self.B, self.B:], i, n)

        for j in range(0, n, self.B):
            write_output(Hbuffer[j//self.B][:, :self.B], n, j)
        write_output(Hbuffer[-1][:, self.B:], n, n)

        return output

# 遠方のものに対してstlipを用いた実装
class FastPropagationFar(nn.Module):

    def __init__(self, cfg, z, pitch_x, pitch_y):
        super().__init__()
        self.cfg = cfg
        self.z = float(z)
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y


    def forward(self, field):
        return field
