from runs import *
if __name__=='__main__':
    names=[k for k in NAMES if k in ('sick','apprentice','multitasker','bull','well_rounded')] if sys.argv[1]=='1' else ['loud','soldier','mutant','lucky','streamer']
    play(names,12,EVAL,'after')
    (D/'after.json').replace(D/('verified'+sys.argv[1]+'.json'))
