"""Combat currency gains, excluding menu changes; not a pickup-object counter."""
class CoinTelemetry:
 def __init__(self):
  self.total=0.;self.seconds=0.;self.wave_coins=0.;self.wave_seconds=0.;self.key=None;self.partial=True
 def update(self,before,after):
  wave=before.get('wave',{})
  key=(before.get('session'),wave.get('number'))
  if before.get('phase')!='combat':return None
  if key!=self.key:
   self.key=key;self.wave_coins=0.;self.wave_seconds=0.
   self.partial=float(wave.get('time_left',0)) < float(wave.get('duration',60))-1
  if after.get('phase')!='combat' or (after.get('session'),after.get('wave',{}).get('number'))!=key:return None
  delta=max(0.,float(after.get('counters',{}).get('materials',0))-float(before.get('counters',{}).get('materials',0)))
  dt=max(0.,float(wave.get('time_left',0))-float(after.get('wave',{}).get('time_left',0)))
  self.total+=delta;self.wave_coins+=delta;self.seconds+=dt;self.wave_seconds+=dt
  return {'coins/combat_material_gain_estimate':self.total,'coins/materials_per_combat_minute_estimate':self.total*60/self.seconds if self.seconds>0 else 0.,'coins/current_wave_materials_estimate':self.wave_coins,'coins/current_wave':wave.get('number',0),'coins/current_wave_partial':int(self.partial)}
