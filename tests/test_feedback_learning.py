from leapgraph import LeapGraph, LearningParams, WalkParams

def make():
    return LeapGraph.from_episodes([["边界感","分寸感"],["边界感","脏话"],["分寸感","规则"],["脏话","兄弟"]], LearningParams(min_cooccurrence=1))

def test_auto_labels_change_related_ranking():
    lg=make(); before=[x for x,_ in lg.related("边界感").top(2)]
    lg.import_auto_labels([
        {"seed":"边界感","candidate":"分寸感","auto_label":"相似","confidence":"0.82"},
        {"seed":"边界感","candidate":"脏话","auto_label":"无用","confidence":"0.8"},
    ])
    after=[x for x,_ in lg.related("边界感").top(2)]
    assert after[0]=="分寸感"
    assert lg.thinking.relations[("边界感","分寸感",lg.thinking.relations[("边界感","分寸感",list(lg.thinking.relations)[0][2])].kind)].status.value=="pending"

def test_author_confirmation_overrides_auto_weight():
    lg=make(); lg.import_auto_labels([{"seed":"边界感","candidate":"脏话","auto_label":"无用"}])
    lg.record_feedback("边界感 -> 脏话","accept")
    assert lg.thinking.relation_weight("边界感","脏话")==1.5
