"""Optional, offline-tested binding for an existing Well-Rounded menu harness."""
from wr_policy import Shop as OfferShop
class Shop(OfferShop):
    def choose(self,menu,state,saved):
        from v4.ui_automation import available_actions
        from v4.rounded_menu import label
        roles={'shop':['buy','reroll','next_wave'],'upgrade':['upgrade_choice']}.get(state['phase'])
        if not roles:return None
        ids={a['id'] for role in roles for a in available_actions(state,role)}
        view=dict(state,ui=dict(state['ui'],actions=[a for a in state['ui']['actions'] if a['id'] in ids]))
        choice=super().choose(menu,view,saved)
        if choice is None:return None
        return label(choice,'wr_offer_transformer',choice['_policy_score'])
