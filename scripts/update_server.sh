#!/usr/bin/env bash
# Run from any directory on the school server. Only update AICO-Intellig main.
set -euo pipefail

fail() {
    printf '停止更新：%s\n' "$*" >&2
    exit 1
}

update_server() {
    local root url before target after
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
    cd -- "$root"
    [[ $(git rev-parse --show-toplevel) == "$root" ]] || fail "脚本目录与 Git 根目录不一致。"
    url=$(git remote get-url --all origin) || fail "未找到 origin。"
    case "${url%.git}" in
        https://github.com/Heliopause-Hyper/AICO_Intellig|git@github.com:Heliopause-Hyper/AICO_Intellig|ssh://git@github.com/Heliopause-Hyper/AICO_Intellig) ;;
        *) fail "origin 与 Heliopause-Hyper/AICO_Intellig 不匹配。" ;;
    esac
    [[ $(git symbolic-ref --quiet --short HEAD) == main ]] || fail "请先检查服务器的分支，当前不在 main。"
    for state in MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD rebase-merge rebase-apply sequencer; do
        [[ ! -e $(git rev-parse --git-path "$state") ]] || fail "有尚未完成的 Git 操作（$state）。"
    done
    if ! git diff --quiet || ! git diff --cached --quiet; then
        git status --short --untracked-files=no
        fail "已跟踪文件有本地修改，请先检查。"
    fi
    before=$(git rev-parse HEAD)
    printf '仓库 %s，当前提交 %.12s\n' "$root" "$before"

    # Keep normal terminal authentication if a VS Code session has expired.
    if [[ ${GIT_ASKPASS:-} == *vscode* || ${GIT_ASKPASS:-} == *.vscode-server/* ]]; then
        unset GIT_ASKPASS VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_IPC_HANDLE
    fi
    git fetch --no-tags origin refs/heads/main || fail "获取 main 失败，请检查网络和 GitHub 认证。"
    target=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
    if [[ $before == "$target" ]]; then
        printf '已是最新版本。\n'
        return
    fi
    git merge-base --is-ancestor "$before" "$target" || fail "服务器有独立提交或历史已分叉，请检查 git log。"
    [[ $(git rev-parse HEAD) == "$before" && $(git symbolic-ref --quiet --short HEAD) == main ]] ||
        fail "获取更新期间仓库状态发生变化。"
    # Protect even ignored data if the incoming tree introduces a colliding path.
    git -c merge.autoStash=false merge --ff-only --no-overwrite-ignore "$target"
    after=$(git rev-parse HEAD)
    [[ $after == "$target" ]] || fail "更新后的提交与获取的 main 不一致。"
    printf '已更新 %.12s → %.12s\n' "$before" "$after"
}

update_server
