import { useCallback, useEffect, useRef, useState } from "react";
import { Welcome } from "./components/Welcome";
import { Workspace } from "./components/Workspace";
import { UpdaterLockScreen } from "./components/UpdaterLockScreen";
import { loadLastWorkspace, recordRecent, deriveName } from "./lib/recents";
import { workspaceSessionKey } from "./lib/sessions";
import { api } from "./lib/ipc";
import type {
  ConversationSummary,
  UpdateInfo,
  WorkspaceBootstrap,
  WorkspaceSession,
} from "./types";

type AppState =
  | { kind: "boot" }
  | { kind: "update_required"; info: UpdateInfo; autoInstall: boolean }
  | { kind: "welcome" }
  | {
      kind: "workspace";
      sessions: WorkspaceSession[];
      activeSessionKey: string;
    };

const startsEmpty =
  new URLSearchParams(window.location.search).get("newWindow") === "1";

/// Maximum time we wait on the boot updater check before falling through to
/// the normal flow. Keeps the app responsive on flaky networks — if the
/// update endpoint is unreachable we don't trap the user on a black canvas.
const BOOT_CHECK_TIMEOUT_MS = 4000;

export default function App() {
  const [state, setState] = useState<AppState>({ kind: "boot" });
  const [bootError, setBootError] = useState<string | null>(null);
  const stateRef = useRef(state);

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  const replaceBootstrap = useCallback((bootstrap: WorkspaceBootstrap) => {
    const activeSessionKey = sessionKeyFromBootstrap(bootstrap);
    setState((current) => ({
      kind: "workspace",
      sessions: upsertBootstrap(
        current.kind === "workspace" ? current.sessions : [],
        bootstrap,
      ),
      activeSessionKey,
    }));
  }, []);

  const openWorkspace = useCallback(async (path: string) => {
    setBootError(null);
    try {
      const bootstrap = await api.openWorkspace(path);
      recordRecent(bootstrap.workspace.path, bootstrap.workspace.name);
      replaceBootstrap(bootstrap);
    } catch (err) {
      setBootError(String(err));
    }
  }, [replaceBootstrap]);

  // Boot sequence, in order:
  //   1. Updater gate — race the check against a short timeout. If an
  //      update is available we render <UpdaterLockScreen /> and stop;
  //      the user can only install or quit (no "Later", no "Skip").
  //   2. Auto-open last workspace (existing behaviour) when no update is
  //      pending. Silent fallback to Welcome on any failure.
  // The whole thing runs once at mount; the in-session <UpdateBadge />
  // still handles mid-session checks via its own 30 min interval.
  useEffect(() => {
    let cancelled = false;

    (async () => {
      // 1. Updater gate.
      try {
        const info = await Promise.race<UpdateInfo | null>([
          api.checkForUpdate(),
          new Promise<null>((resolve) =>
            window.setTimeout(() => resolve(null), BOOT_CHECK_TIMEOUT_MS),
          ),
        ]);
        if (cancelled) return;
        if (info && info.available && info.version) {
          setState({ kind: "update_required", info, autoInstall: false });
          return;
        }
      } catch {
        // Silent: a failed check (offline, server down, manifest 5xx)
        // shouldn't prevent the app from booting. The mid-session badge
        // will retry later, and the next launch will re-gate cleanly.
      }

      // 2. Auto-open last workspace, falling back to Welcome.
      if (cancelled) return;
      if (startsEmpty) {
        setState({ kind: "welcome" });
        return;
      }
      const last = loadLastWorkspace();
      if (!last) {
        setState({ kind: "welcome" });
        return;
      }
      try {
        const bootstrap = await api.openWorkspace(last);
        if (cancelled) return;
        recordRecent(bootstrap.workspace.path, bootstrap.workspace.name);
        replaceBootstrap(bootstrap);
      } catch {
        if (!cancelled) setState({ kind: "welcome" });
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  // Mid-session escalation: when the <UpdateBadge /> in Workspace fires
  // "sinew:install-update" (user clicked "Install & restart" in the
  // popover), we swap the whole window to the lock screen with
  // `autoInstall` enabled. From there the screen runs the same download
  // → install → auto-restart flow as the boot gate. This means the
  // policy is identical regardless of entry point: once the user
  // commits to installing, Sinew becomes uninteractive until the update
  // is applied or they quit.
  useEffect(() => {
    const handler = (event: WindowEventMap["sinew:install-update"]) => {
      const info = event.detail?.info;
      if (!info || !info.available || !info.version) return;
      setState({ kind: "update_required", info, autoInstall: true });
    };
    window.addEventListener("sinew:install-update", handler);
    return () => window.removeEventListener("sinew:install-update", handler);
  }, []);

  const backToWelcome = useCallback(() => {
    void api.resetWindowTitle().catch(() => {
      // best-effort; leaving the previous title is harmless
    });
    setState({ kind: "welcome" });
  }, []);

  const updateWorkspaceConversations = useCallback(
    (workspacePath: string, conversations: ConversationSummary[]) => {
      setState((current) => {
        if (current.kind !== "workspace") return current;
        return {
          ...current,
          sessions: current.sessions.map((session) =>
            session.workspacePath === workspacePath
              ? {
                  ...session,
                  bootstrap: {
                    ...session.bootstrap,
                    conversations,
                  },
                }
              : session,
          ),
        };
      });
    },
    [],
  );

  const selectSession = useCallback(
    async (workspacePath: string, conversationId: string) => {
      const key = workspaceSessionKey(workspacePath, conversationId);
      const current = stateRef.current;
      let base: WorkspaceSession | undefined;
      if (current.kind === "workspace") {
        const existing = current.sessions.find((session) => session.key === key);
        base =
          existing ??
          current.sessions.find((session) => session.workspacePath === workspacePath);
        if (existing) {
          setState({ ...current, activeSessionKey: key });
        }
      }

      try {
        if (!base) {
          const opened = await api.openWorkspace(workspacePath);
          recordRecent(opened.workspace.path, opened.workspace.name);
          base = sessionFromBootstrap(opened);
        }

        const [activeConversation, conversations] = await Promise.all([
          api.loadConversation(workspacePath, conversationId),
          api.listConversations(workspacePath),
        ]);
        if (
          activeConversation.id !== conversationId ||
          activeConversation.workspaceId !== workspacePath
        ) {
          return;
        }

        const bootstrap: WorkspaceBootstrap = {
          ...base.bootstrap,
          conversations,
          activeConversation,
        };
        setState((nextCurrent) => ({
          kind: "workspace",
          sessions: upsertBootstrap(
            nextCurrent.kind === "workspace" ? nextCurrent.sessions : [],
            bootstrap,
          ),
          activeSessionKey: key,
        }));
      } catch (err) {
        console.error(err);
      }
    },
    [],
  );

  const createConversationSession = useCallback(async (workspacePath?: string) => {
    const current = stateRef.current;
    const targetWorkspacePath =
      workspacePath ??
      (current.kind === "workspace"
        ? current.sessions.find(
            (session) => session.key === current.activeSessionKey,
          )?.workspacePath
        : undefined);
    if (!targetWorkspacePath) return;

    try {
      const bootstrap = await api.createConversation(targetWorkspacePath);
      recordRecent(bootstrap.workspace.path, bootstrap.workspace.name);
      replaceBootstrap(bootstrap);
    } catch (err) {
      console.error(err);
    }
  }, [replaceBootstrap]);

  const renameConversationSession = useCallback(
    async (workspacePath: string, conversationId: string, title: string) => {
      try {
        const conversations = await api.renameConversation(
          workspacePath,
          conversationId,
          title,
        );
        setState((current) => {
          if (current.kind !== "workspace") return current;
          return {
            ...current,
            sessions: current.sessions.map((session) =>
              session.workspacePath === workspacePath
                ? {
                    ...session,
                    bootstrap: {
                      ...session.bootstrap,
                      conversations,
                      activeConversation:
                        session.conversationId === conversationId
                          ? { ...session.bootstrap.activeConversation, title }
                          : session.bootstrap.activeConversation,
                    },
                  }
                : session,
            ),
          };
        });
      } catch (err) {
        console.error(err);
      }
    },
    [],
  );

  const deleteConversationSession = useCallback(
    async (workspacePath: string, conversationId: string) => {
      try {
        const bootstrap = await api.deleteConversation(workspacePath, conversationId);
        const deletedKey = workspaceSessionKey(workspacePath, conversationId);
        const replacementKey = sessionKeyFromBootstrap(bootstrap);
        setState((current) => {
          const remainingSessions =
            current.kind === "workspace"
              ? current.sessions.filter((session) => session.key !== deletedKey)
              : [];
          const sessions = upsertBootstrap(remainingSessions, bootstrap);
          const activeSessionKey =
            current.kind === "workspace" &&
            current.activeSessionKey !== deletedKey &&
            sessions.some((session) => session.key === current.activeSessionKey)
              ? current.activeSessionKey
              : replacementKey;
          return { kind: "workspace", sessions, activeSessionKey };
        });
      } catch (err) {
        console.error(err);
      }
    },
    [],
  );

  if (state.kind === "boot") {
    // Minimal splash while the updater check resolves. Pure canvas — the
    // real updater UI (or Welcome) takes over within a few hundred ms on
    // a healthy network, ~4s worst case before the timeout fires.
    return <div className="app-boot" aria-hidden="true" />;
  }

  if (state.kind === "update_required") {
    return (
      <UpdaterLockScreen info={state.info} autoInstall={state.autoInstall} />
    );
  }

  if (state.kind === "welcome") {
    return (
      <Welcome
        onPick={openWorkspace}
        error={bootError}
        deriveName={deriveName}
      />
    );
  }

  const activeSession = state.sessions.find(
    (session) => session.key === state.activeSessionKey,
  ) ?? state.sessions[0];

  if (!activeSession) {
    return (
      <Welcome
        onPick={openWorkspace}
        error={bootError}
        deriveName={deriveName}
      />
    );
  }

  return (
    <Workspace
      bootstrap={activeSession.bootstrap}
      sessions={state.sessions}
      activeSessionKey={activeSession.key}
      onSwitchWorkspace={backToWelcome}
      onSelectSession={selectSession}
      onCreateConversationSession={createConversationSession}
      onRenameConversationSession={renameConversationSession}
      onDeleteConversationSession={deleteConversationSession}
      onWorkspaceConversationsReplace={updateWorkspaceConversations}
      onBootstrapReplace={replaceBootstrap}
    />
  );
}

function sessionKeyFromBootstrap(bootstrap: WorkspaceBootstrap): string {
  return workspaceSessionKey(
    bootstrap.workspace.path,
    bootstrap.activeConversation.id,
  );
}

function sessionFromBootstrap(bootstrap: WorkspaceBootstrap): WorkspaceSession {
  const conversationId = bootstrap.activeConversation.id;
  const workspacePath = bootstrap.workspace.path;
  return {
    key: workspaceSessionKey(workspacePath, conversationId),
    workspacePath,
    conversationId,
    bootstrap,
  };
}

function upsertBootstrap(
  sessions: WorkspaceSession[],
  bootstrap: WorkspaceBootstrap,
): WorkspaceSession[] {
  const nextSession = sessionFromBootstrap(bootstrap);
  let replaced = false;
  const next = sessions.map((session) => {
    if (session.key === nextSession.key) {
      replaced = true;
      return nextSession;
    }
    if (session.workspacePath === nextSession.workspacePath) {
      return {
        ...session,
        bootstrap: {
          ...session.bootstrap,
          workspace: bootstrap.workspace,
          conversations: bootstrap.conversations,
          modeModelSettings: bootstrap.modeModelSettings,
        },
      };
    }
    return session;
  });
  return replaced ? next : [...next, nextSession];
}
