from . import competitive as c
from .advanced import specs

if __name__=='__main__':
    old=[*specs(),*c.specs()]
    rank=[dict(name=f'rank_penalty{p}',family='rank',params=dict(penalty=p)) for p in [.0001,.001,.01]]
    c.specs=lambda:iter([*rank,*old]);c.run()
