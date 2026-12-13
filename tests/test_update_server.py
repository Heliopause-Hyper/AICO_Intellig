"""Use real Git repositories, replacing only the network transport in the shell."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/update_server.sh"


class UpdateServerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.remote = self.home / "upstream"
        self.repo = self.home / "AICO-Intellig"
        self.env = dict(PATH=os.environ["PATH"], HOME=str(self.home), TMPDIR=str(self.home),
                        GIT_CONFIG_NOSYSTEM="1",
                        GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file",
                        GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.org",
                        GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.org")
        self.git(self.home, "init", "-q")
        self.git(self.remote, "init", "-q", "-b", "main")
        (self.remote / "scripts").mkdir()
        shutil.copy(SCRIPT, self.remote / "scripts")
        (self.remote / ".gitignore").write_text("results/\n")
        self.commit(self.remote, "first")
        self.git(self.home, "clone", "-q", str(self.remote), str(self.repo))
        self.git(self.repo, "remote", "set-url", "origin", "https://github.com/Heliopause-Hyper/AICO_Intellig.git")
        self.start = self.git(self.repo, "rev-parse", "HEAD")
        self.commit(self.remote, "second")

    def git(self, path, *args):
        path.mkdir(exist_ok=True)
        return subprocess.check_output(["git", *args], cwd=path, env=self.env, text=True).strip()

    def commit(self, path, value):
        (path / "code").write_text(value)
        self.git(path, "add", ".")
        self.git(path, "commit", "-qm", value)

    def update(self, success=False):
        command = """
        git() {
            if [[ $1 == fetch ]]; then
                command git fetch --no-tags "$HOME/upstream" refs/heads/main
            else
                command git "$@"
            fi
        }
        source "$HOME/AICO-Intellig/scripts/update_server.sh"
        """
        p = subprocess.run(["bash", "-c", command], cwd=self.home, env=self.env,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
        return p

    def test_fast_forward_and_repeat(self):
        local = self.repo / "results/data"
        local.parent.mkdir()
        local.write_text("archive")
        self.update(True)
        self.assertEqual(self.git(self.repo, "rev-parse", "HEAD"), self.git(self.remote, "rev-parse", "HEAD"))
        self.assertIn("最新", self.update(True).stdout)
        self.assertEqual(local.read_text(), "archive")

    def test_wrong_remote_and_branch(self):
        self.git(self.repo, "checkout", "-qb", "lab")
        self.assertIn("分支", self.update().stderr)
        self.git(self.repo, "checkout", "-q", "main")
        self.git(self.repo, "remote", "set-url", "origin", "https://github.com/Heliopause-Hyper/AICO1.git")
        self.assertIn("不匹配", self.update().stderr)

    def test_dirty_and_staged_files(self):
        (self.repo / "code").write_text("mine")
        self.update()
        self.git(self.repo, "add", "code")
        self.update()
        self.assertEqual(self.git(self.repo, "show", ":code"), "mine")
        self.assertEqual(self.git(self.repo, "rev-parse", "HEAD"), self.start)

    def test_divergence(self):
        self.commit(self.repo, "local")
        self.assertIn("分叉", self.update().stderr)
        self.assertEqual((self.repo / "code").read_text(), "local")

    def test_ignored_name_collision(self):
        for base in (self.repo, self.remote):
            (base / "results").mkdir()
            (base / "results/data").write_text(base.name)
        self.git(self.remote, "add", "-f", "results/data")
        self.git(self.remote, "commit", "-qm", "collision")
        self.update()
        self.assertEqual((self.repo / "results/data").read_text(), self.repo.name)
        self.assertEqual(self.git(self.repo, "rev-parse", "HEAD"), self.start)
