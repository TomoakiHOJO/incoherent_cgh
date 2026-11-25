"""Fast direct-autograd intensity estimates for thinning either or both planes."""
import torch
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint

from optics.incoherent_phase_estimators import PhaseTileIntensityEstimator
from optics.incoherent_sampling_moments import unbiased_subset_intensity,unbiased_two_plane_intensity


class TwoPlaneTileIntensityEstimator(PhaseTileIntensityEstimator):
    def _rows(self,selected,waves):
        ids=torch.as_tensor(selected,dtype=torch.long,device=self.tile_masks.device)
        if waves.ndim!=3 or ids.ndim!=2 or len(ids)!=len(waves):
            raise ValueError('Need [M,N,N] waves and [M,k] IDs')
        if not 2<=ids.shape[1]<=self.total_tiles:raise ValueError('Need 2 <= k <= total tiles')
        if bool(((ids<0)|(ids>=self.total_tiles)).any()) or bool((ids.sort(1).values.diff(dim=1)==0).any()):
            raise ValueError('Each mask must contain distinct valid IDs')
        return ids

    def estimates(self,amplitude,phase,waves,*,amplitude_ids=None,phase_ids=None,amplitude_batch=1):
        if amplitude_ids is None:
            if phase_ids is None:
                return self._propagate('z1',self.phase_input(amplitude,phase,waves)).abs().square()
            return self.estimates_independent_masks(amplitude,phase,waves,phase_ids)
        ids=self._rows(amplitude_ids,waves)
        masks=self.tile_masks[ids].permute(1,0,2,3)
        value=self._propagate('zh',(amplitude*waves).unsqueeze(0)*masks)*torch.exp(1j*phase)
        if phase_ids is None:
            fields=self._propagate('z1',value)
            return unbiased_subset_intensity(fields.sum(0).abs().to(torch.float64).square(),
                                             fields.abs().to(torch.float64).square().sum(0),
                                             self.total_tiles,len(ids[0]))
        phase_ids=self._rows(phase_ids,waves)
        phase_masks=self.tile_masks[phase_ids].permute(1,0,2,3)
        if not isinstance(amplitude_batch,int) or amplitude_batch<1:raise ValueError('amplitude_batch must be positive')
        # Split only the leading amplitude-tile batch if desired. Each FFT is
        # still the original full-window 2D ASM; no optical tiling approximation.
        outputs=[self._propagate('z1',chunk.unsqueeze(1)*phase_masks.unsqueeze(0))
                 for chunk in value.split(amplitude_batch,dim=0)]
        fields=torch.cat(outputs,dim=0) if len(outputs)>1 else outputs[0]
        return unbiased_two_plane_intensity(fields,self.total_tiles,self.total_tiles)


    def estimates_checkpointed(self, amplitude, phase, waves, *, amplitude_ids=None,
                               phase_ids=None, amplitude_batch=1, wave_batch=10):
        """Exact estimator with activation checkpointing over incident waves.

        Masks and waves are explicit fixed inputs, never sampled in recompute.
        Concatenate all estimates before the global U loss / single Adam update.
        Only the leading wave batch is split; every spatial FFT stays unchanged.
        Original forwards/adjoints retain their training counters; extra forwards
        are recorded separately under ``recompute``.
        """
        if not isinstance(wave_batch,int) or wave_batch<1:
            raise ValueError('wave_batch must be a positive integer')
        outputs=[]
        for start in range(0,len(waves),wave_batch):
            end=start+wave_batch
            ai=None if amplitude_ids is None else amplitude_ids[start:end]
            pi=None if phase_ids is None else phase_ids[start:end]
            def run(a,p,w,ai=ai,pi=pi):
                return self.estimates(a,p,w,amplitude_ids=ai,phase_ids=pi,
                                      amplitude_batch=amplitude_batch)
            outputs.append(checkpoint(run,amplitude,phase,waves[start:end],
                use_reentrant=False,preserve_rng_state=False,
                context_fn=lambda:(nullcontext(),self.count_scope('recompute'))))
        return torch.cat(outputs,dim=0)
