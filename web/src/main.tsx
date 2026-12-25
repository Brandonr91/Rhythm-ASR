import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

const SW_RELOAD_GUARD_KEY = "rhythm_asr_sw_reload_ts_v1";

function triggerSafeShellReload(): void {
  try {
    const now = Date.now();
    const last = Number(window.sessionStorage.getItem(SW_RELOAD_GUARD_KEY) || "0");
    if (Number.isFinite(last) && now - last < 10_000) {
      return;
    }
    window.sessionStorage.setItem(SW_RELOAD_GUARD_KEY, String(now));
  } catch {
    // Ignore storage restriction and allow single reload below
  }
  window.location.reload();
}

if (import.meta.env.PROD && "serviceWorker" in navigator) {
  const hadControllerAtBoot = Boolean(navigator.serviceWorker.controller);
  let reloadScheduled = false;
  const scheduleUpgradeReload = () => {
    if (!hadControllerAtBoot || reloadScheduled) return;
    reloadScheduled = true;
    triggerSafeShellReload();
  };

  navigator.serviceWorker.addEventListener("controllerchange", scheduleUpgradeReload);
  navigator.serviceWorker.addEventListener("message", (event) => {
    const data = event.data as { type?: unknown } | null;
    if (data && data.type === "SW_UPDATED") {
      scheduleUpgradeReload();
    }
  });

  window.addEventListener("load", () => {
    navigator.serviceWorker
      .register("/sw.js")
      .then((reg) => {
        const checkUpdate = () => {
          if (document.visibilityState === "visible") {
            void reg.update().catch(() => {});
          }
        };
        document.addEventListener("visibilitychange", checkUpdate);
      })
      .catch(() => {
        // Service worker registration is optional
      });
  });
}

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  );
}
