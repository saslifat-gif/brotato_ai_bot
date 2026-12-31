class RollLedger:
    """Track shop rerolls separately from upgrades and unconfirmed UI clicks."""
    def __init__(self):
        self.wave=None

    def observe(self,state,requests,saved):
        wave=state['wave']['number']
        cash=state['counters']['materials']
        build=state['build']
        items=build.get('items') or ()
        grant=sum(int(e['value']) for item in items for e in item.get('effects',())
                  if e.get('key')=='free_rerolls' and isinstance(e.get('value'),(int,float)))
        inventory=tuple(sorted(i['id'] for i in [*items,*build['weapons']]))
        page=tuple(sorted((a['id'],(a.get('choice') or {}).get('id',''))
                          for a in state['ui']['actions'] if a.get('name')=='BuyButton'))
        saved=saved or {}
        valid=(saved.get('wave',wave)==wave and saved.get('cash',cash)==cash
               and all(type(saved.get(k)) is int and saved[k]>=0 for k in ('free','paid')))
        if self.wave!=wave or requests<self.requests:
            self.pending=False
            self.wave=wave
            self.paid=max(0,requests-grant)
            self.free=max(0,grant-requests)
            source='inventory'
            if valid:
                self.paid,self.free=saved['paid'],saved['free']
                source='snapshot'
        else:
            source='unchanged'
            self.pending=self.pending or requests>self.requests
            if inventory!=self.inventory:
                self.free=max(0,self.free+grant-self.grant)
                self.pending=False
                source='inventory change'
            elif self.pending and (page!=self.page or cash<self.cash):
                self.pending=False
                if cash<self.cash:
                    self.paid+=1
                    self.free=0
                    source='paid roll'
                else:
                    self.free=max(0,self.free-1)
                    source='free roll'
            # A free roll does not change cash. The save can lag one or
            # more pages, so never restore a consumed roll from that save.
            if valid and saved['paid']==self.paid and saved['free']<=self.free:
                self.free=saved['free']
                source='snapshot'
        self.requests,self.cash,self.page=requests,cash,page
        self.inventory,self.grant=inventory,grant
        return self.paid,self.free,source
