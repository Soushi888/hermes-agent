"""skill_manage refuses every write on a skill read from ``skills.external_dirs``.

An external dir is owned elsewhere (a deployed release, another repository): an edit in place never
reaches git and is lost at the next deploy. Every write action (create, edit, patch, write_file,
remove_file, delete) refuses there and names the root; reads are unchanged; the profile skills dir
and ``skills.create_dir`` stay writable, and a local copy of a name wins as the loader resolves it.
Each test runs on a scratch HERMES_HOME with a real config.yaml.
"""

import json
from pathlib import Path

import pytest

OLD = "Body with OLD_MARKER here."


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Scratch HERMES_HOME with an empty local skills dir and an external dir in config.yaml."""
    hermes = tmp_path / ".hermes"
    (hermes / "skills").mkdir(parents=True)
    external = tmp_path / "release" / "skills"
    external.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_hermes_home_cache", None, raising=False)
    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", hermes / "skills")
    _write_config(hermes, f"skills:\n  external_dirs:\n    - {external}\n")
    yield hermes, external
    from agent import skill_utils as su
    su._raw_config_cache_clear()
    su._external_dirs_cache_clear()


def _write_config(hermes: Path, body: str) -> None:
    (hermes / "config.yaml").write_text(body, encoding="utf-8")
    from agent import skill_utils as su
    su._raw_config_cache_clear()
    su._external_dirs_cache_clear()


def _skill_md(name: str, body: str = OLD) -> str:
    return (f"---\nname: {name}\ndescription: Use when testing the external guard. Refuses writes.\n"
            f"---\n\n# {name}\n\n{body}\n")


def _make_skill(root: Path, name: str, body: str = OLD) -> Path:
    skill_dir = root / name
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(_skill_md(name, body), encoding="utf-8")
    (skill_dir / "references" / "note.md").write_text("# Note\n", encoding="utf-8")
    return skill_dir


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _call(**kwargs) -> dict:
    from tools.skill_manager_tool import skill_manage
    return json.loads(skill_manage(**kwargs))


WRITES = {
    "edit": dict(action="edit", content=_skill_md("ext-skill", "Rewritten.")),
    "patch": dict(action="patch", old_string="OLD_MARKER", new_string="NEW_MARKER"),
    "patch_reference": dict(action="patch", file_path="references/note.md",
                            old_string="# Note", new_string="# Changed"),
    "write_file_new": dict(action="write_file", file_path="references/new.md", file_content="# New\n"),
    "write_file_overwrite": dict(action="write_file", file_path="references/note.md",
                                 file_content="# Overwritten\n"),
    "remove_file": dict(action="remove_file", file_path="references/note.md"),
    "delete": dict(action="delete"),
}


class TestExternalOnlySkillIsReadOnly:
    @pytest.mark.parametrize("label", sorted(WRITES))
    def test_every_write_action_is_refused_and_leaves_the_files(self, home, label):
        hermes, external = home
        _make_skill(external, "ext-skill")
        before = _snapshot(external)

        res = _call(name="ext-skill", **WRITES[label])

        assert res["success"] is False, res
        assert "read from an external directory" in res["error"]
        assert str(external.resolve()) in res["error"]
        assert "worktree and a PR" in res["error"]
        assert _snapshot(external) == before
        assert not (hermes / "skills" / "ext-skill").exists()

    def test_batch_operations_are_refused_too(self, home):
        _hermes, external = home
        _make_skill(external, "ext-skill")
        before = _snapshot(external)

        res = _call(action="", name="", operations=[
            {"action": "patch", "name": "ext-skill", "old_string": "OLD_MARKER", "new_string": "NEW"}])

        assert res.get("success") is not True, res
        assert "read from an external directory" in json.dumps(res)
        assert _snapshot(external) == before

    def test_create_of_a_name_that_exists_only_externally_is_refused(self, home):
        hermes, external = home
        _make_skill(external, "ext-skill")
        before = _snapshot(external)

        res = _call(action="create", name="ext-skill", content=_skill_md("ext-skill", "A local copy."))

        assert res["success"] is False, res
        assert "read from an external directory" in res["error"]
        assert not (hermes / "skills" / "ext-skill").exists()
        assert _snapshot(external) == before

    def test_a_local_link_into_an_external_dir_is_refused(self, home):
        hermes, external = home
        target = _make_skill(external, "ext-skill")
        (hermes / "skills" / "ext-skill").symlink_to(target, target_is_directory=True)
        before = _snapshot(external)

        res = _call(name="ext-skill", **WRITES["patch"])

        assert res["success"] is False, res
        assert "read from an external directory" in res["error"]
        assert _snapshot(external) == before

    def test_skill_view_still_reads_the_external_skill(self, home):
        _hermes, external = home
        _make_skill(external, "ext-skill")
        from tools.skills_tool import skill_view

        res = json.loads(skill_view("ext-skill"))

        assert res["success"] is True, res
        assert "OLD_MARKER" in res["content"]


class TestRestoreDoesNotShadowAnExternalSkill:
    """`hermes curator restore` puts an archived skill back in the local dir; a name that also exists
    under skills.external_dirs would come back as a local copy that silently shadows the external one."""

    def _archive(self, hermes: Path, name: str) -> Path:
        archived = _make_skill(hermes / "skills" / ".archive", name, body="Archived copy.")
        return archived

    def test_restore_of_a_name_that_exists_externally_is_refused(self, home):
        hermes, external = home
        _make_skill(external, "ext-skill")
        archived = self._archive(hermes, "ext-skill")
        before = _snapshot(external)
        from tools.skill_usage import restore_skill

        ok, msg = restore_skill("ext-skill")

        assert ok is False, msg
        assert "read from an external directory" in msg
        assert str(external.resolve()) in msg
        assert not (hermes / "skills" / "ext-skill").exists()
        assert (archived / "SKILL.md").exists()
        assert _snapshot(external) == before

    def test_restore_matches_the_external_frontmatter_name_too(self, home):
        hermes, external = home
        renamed = _make_skill(external, "dir-name")
        (renamed / "SKILL.md").write_text(_skill_md("display-name"), encoding="utf-8")
        self._archive(hermes, "display-name")
        from tools.skill_usage import restore_skill

        ok, msg = restore_skill("display-name")

        assert ok is False, msg
        assert "read from an external directory" in msg
        assert not (hermes / "skills" / "display-name").exists()

    def test_restore_of_a_local_only_name_still_works(self, home):
        hermes, _external = home
        self._archive(hermes, "mine")
        from tools.skill_usage import restore_skill

        ok, msg = restore_skill("mine")

        assert ok is True, msg
        assert (hermes / "skills" / "mine" / "SKILL.md").exists()


class TestLinkFarmExternalDir:
    """The D13 layout: skills.external_dirs is a farm of absolute links, one per top-level entry of
    another tree (the deployed release). A skill resolves under the release, not under the farm, and
    must be refused all the same, nested (utilities/nested) or top-level (top)."""

    @pytest.fixture
    def farm(self, tmp_path, monkeypatch):
        hermes = tmp_path / ".hermes"
        (hermes / "skills").mkdir(parents=True)
        release = tmp_path / "claude" / "skills"
        _make_skill(release, "top")
        _make_skill(release / "utilities", "nested")
        farm = hermes / "LIFEOS" / "SKILLS"
        farm.mkdir(parents=True)
        for entry in ("top", "utilities"):
            (farm / entry).symlink_to(release / entry, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes))
        import hermes_constants
        monkeypatch.setattr(hermes_constants, "_hermes_home_cache", None, raising=False)
        from tools import skills_tool
        monkeypatch.setattr(skills_tool, "SKILLS_DIR", hermes / "skills")
        _write_config(hermes, f"skills:\n  external_dirs:\n    - {farm}\n")
        yield hermes, farm, release
        from agent import skill_utils as su
        su._raw_config_cache_clear()
        su._external_dirs_cache_clear()

    @pytest.mark.parametrize("skill", ["top", "nested"])
    @pytest.mark.parametrize("label", sorted(WRITES))
    def test_every_write_through_the_farm_is_refused(self, farm, skill, label):
        hermes, farm_dir, release = farm
        before = _snapshot(release)
        args = dict(WRITES[label])
        if label == "edit":
            args["content"] = _skill_md(skill, "Rewritten.")

        res = _call(name=skill, **args)

        assert res["success"] is False, res
        assert "read from an external directory" in res["error"]
        assert str(farm_dir.resolve()) in res["error"]
        assert _snapshot(release) == before
        assert not (hermes / "skills" / skill).exists()

    @pytest.mark.parametrize("skill", ["top", "nested"])
    def test_create_of_a_name_only_in_the_farm_is_refused(self, farm, skill):
        hermes, _farm_dir, release = farm
        before = _snapshot(release)

        res = _call(action="create", name=skill, content=_skill_md(skill, "A local copy."))

        assert res["success"] is False, res
        assert "read from an external directory" in res["error"]
        assert not (hermes / "skills" / skill).exists()
        assert _snapshot(release) == before

    @pytest.mark.parametrize("skill", ["top", "nested"])
    def test_restore_of_a_name_in_the_farm_is_refused(self, farm, skill):
        hermes, _farm_dir, _release = farm
        _make_skill(hermes / "skills" / ".archive", skill, body="Archived copy.")
        from tools.skill_usage import restore_skill

        ok, msg = restore_skill(skill)

        assert ok is False, msg
        assert "read from an external directory" in msg
        assert not (hermes / "skills" / skill).exists()

    def test_bundled_sync_sees_the_farm_skills_and_defers_to_them(self, farm):
        from tools.skills_sync import _build_external_skill_index

        assert {"top", "nested"} <= _build_external_skill_index()

    def test_a_farm_link_out_to_a_local_skill_stays_writable(self, farm):
        hermes, farm_dir, _release = farm
        local_dir = _make_skill(hermes / "skills", "mine")
        (farm_dir / "mine").symlink_to(local_dir, target_is_directory=True)

        res = _call(name="mine", **WRITES["patch"])

        assert res["success"] is True, res
        assert "NEW_MARKER" in (local_dir / "SKILL.md").read_text(encoding="utf-8")


class TestWritableTiersAreUnchanged:
    def test_same_name_local_and_external_writes_the_local_copy(self, home):
        hermes, external = home
        local_dir = _make_skill(hermes / "skills", "both")
        _make_skill(external, "both")
        before = _snapshot(external)

        res = _call(name="both", **WRITES["patch"])

        assert res["success"] is True, res
        assert "NEW_MARKER" in (local_dir / "SKILL.md").read_text(encoding="utf-8")
        assert _snapshot(external) == before

    def test_local_only_skill_takes_every_write(self, home):
        hermes, _external = home
        _call(action="create", name="mine", content=_skill_md("mine"))
        assert _call(name="mine", **WRITES["patch"])["success"] is True
        assert _call(action="write_file", name="mine", file_path="references/a.md",
                     file_content="# A\n")["success"] is True
        assert _call(action="remove_file", name="mine", file_path="references/a.md")["success"] is True
        assert _call(action="delete", name="mine")["success"] is True
        assert not (hermes / "skills" / "mine").exists()

    def test_create_dir_listed_as_external_stays_writable(self, home, tmp_path):
        hermes, external = home
        fleet = tmp_path / "fleet-skills"
        fleet.mkdir()
        _write_config(hermes, f"skills:\n  create_dir: {fleet}\n  external_dirs:\n    - {fleet}\n    - {external}\n")

        assert _call(action="create", name="shared", content=_skill_md("shared"))["success"] is True
        assert _call(name="shared", **WRITES["patch"])["success"] is True
        assert "NEW_MARKER" in (fleet / "shared" / "SKILL.md").read_text(encoding="utf-8")

    def test_external_root_holding_the_local_dir_does_not_lock_local_skills(self, home, tmp_path):
        hermes, _external = home
        _write_config(hermes, f"skills:\n  external_dirs:\n    - {hermes}\n")
        local_dir = _make_skill(hermes / "skills", "mine")

        assert _call(name="mine", **WRITES["patch"])["success"] is True
        assert "NEW_MARKER" in (local_dir / "SKILL.md").read_text(encoding="utf-8")
