import json
from v4.marathon_progress import progress


def test_victories(tmp_path):
    roster = {"character_a", "character_b", "character_c"}
    assert progress(tmp_path, roster) == (0, 3)

    def add(i, char, result="victory", diff=5, wave=20):
        path = tmp_path/"run"/f"match-{i:03}"
        path.mkdir(parents=True)
        (path/"opening.json").write_text(json.dumps({"choices":[{"selection":"character_"+char},{"selection":f"difficulty_{diff}"}]}))
        (path/"status.json").write_text(json.dumps({"wave":wave,"outcome":result}))
        return path

    add(1,"a")
    add(2,"a")
    add(3,"b","death")
    add(4,"b",diff=4)
    add(5,"b",wave=19)
    add(6,"other")
    (add(7,"b")/"opening.json").write_text("{")
    (add(8,"b")/"status.json").unlink()
    assert progress(tmp_path, roster) == (1, 3)
    add(9,"c")
    assert progress(tmp_path, roster) == (2, 3)
