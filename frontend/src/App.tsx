import { useEffect, useState } from "react";
import { BookMarked, Compass, FlaskConical, Settings } from "lucide-react";
import { fetchCatalog } from "./api";
import { DeveloperModeDrawer } from "./components/DeveloperModeDrawer";
import { MechanismQueryView } from "./components/MechanismQueryView";
import { ProviderSettingsModal } from "./components/ProviderSettingsModal";
import { SynthesisPlannerView } from "./components/SynthesisPlannerView";
import { TextbookCatalogView } from "./components/TextbookCatalogView";
import type { CatalogResponse } from "./types";

type ActiveTab = "query" | "synthesis" | "catalog";

export default function App() {
  const [tab, setTab] = useState<ActiveTab>("query");
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [devModeOpen, setDevModeOpen] = useState(false);

  useEffect(() => {
    fetchCatalog()
      .then(setCatalog)
      .catch(() => {});
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const isCtrlOne =
        (e.ctrlKey || e.metaKey) &&
        !e.altKey &&
        (e.key === "1" || e.code === "Digit1" || e.code === "Numpad1");
      if (isCtrlOne) {
        e.preventDefault();
        e.stopPropagation();
        setDevModeOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, []);

  const navItems: { id: ActiveTab; label: string; icon: typeof FlaskConical }[] = [
    { id: "query", label: "机理预测", icon: FlaskConical },
    { id: "synthesis", label: "合成路径", icon: Compass },
    { id: "catalog", label: "教材目录", icon: BookMarked },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-paper text-ink">
      <header className="sticky top-0 z-30 border-b border-paper-rule/80 bg-paper/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-4 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => setTab("query")}
            className="flex items-center gap-2 text-left"
          >
            <svg
              width="22"
              height="22"
              viewBox="0 0 28 28"
              fill="none"
              aria-hidden="true"
              className="shrink-0 text-indigoChem"
            >
              <polygon
                points="14,2.5 24,8.25 24,19.75 14,25.5 4,19.75 4,8.25"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinejoin="round"
              />
              <circle cx="14" cy="14" r="5" stroke="currentColor" strokeWidth="1.6" />
            </svg>
            <span className="font-serif text-[15px] font-semibold tracking-tight text-ink">
              有机机理
            </span>
          </button>

          <nav
            className="flex items-center gap-0.5 rounded-full border border-paper-rule/90 bg-paper-subtle/70 p-0.5"
            aria-label="主导航"
          >
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-xs font-medium transition ${
                    active
                      ? "bg-paper-card text-ink shadow-sm"
                      : "text-ink-secondary hover:text-ink"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="inline-flex h-8 w-8 items-center justify-center rounded-full text-ink-secondary transition hover:bg-paper-subtle hover:text-ink"
            title="扩展设置"
            aria-label="扩展设置"
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-6 sm:px-6">
        {tab === "query" && <MechanismQueryView />}
        {tab === "synthesis" && <SynthesisPlannerView />}
        {tab === "catalog" && <TextbookCatalogView catalog={catalog} />}
      </main>

      <ProviderSettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
      <DeveloperModeDrawer open={devModeOpen} onClose={() => setDevModeOpen(false)} />
    </div>
  );
}
