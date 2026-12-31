"""Use the same WR-SMG Transformer stack with the selected policy priors."""
from validate90 import verify, Phase, PROFILES, STYLES
class Candidate(Phase):
    def style(self,g,w):
        if w==14:return (0,4,34,6,1.4,1)
        if w==19:return (0,3,26,8,1.1,1)
        if w in (16,18):return (0,4,18,5,1.35,1)
        if w in (9,11):return (1.4,3,10,4,1.4,1)
        return super().style(g,w)
