import { useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, Bookmark, Loader2, Search } from "lucide-react";
import { fetchMechanism } from "../api";
import type { CatalogReactionSummary, CatalogResponse, MechanismDetail } from "../types";
import { MechanismViewer } from "./MechanismViewer";

interface TextbookCatalogViewProps {
  catalog: CatalogResponse | null;
}

export function TextbookCatalogView({ catalog }: TextbookCatalogViewProps) {
  const [search, setSearch] = useState("");
  const [selectedFamily, setSelectedFamily] = useState<string>("全部");
  const [namedOnly, setNamedOnly] = useState(false);

  const [selectedMech, setSelectedMech] = useState<MechanismDetail | null>(null);
  const [loadingMech, setLoadingMech] = useState(false);

  const filtered = useMemo(() => {
    if (!catalog) return [];
    const q = search.trim().toLowerCase();
    return catalog.reactions.filter((r) => {
      if (namedOnly && !r.is_named) return false;
      if (selectedFamily !== "全部" && r.family !== selectedFamily) return false;
      if (!q) return true;
      return (
        r.name_zh.toLowerCase().includes(q) ||
        r.name_en.toLowerCase().includes(q) ||
        r.code.toLowerCase().includes(q) ||
        r.reagents.toLowerCase().includes(q) ||
        r.summary_zh.toLowerCase().includes(q)
      );
    });
  }, [catalog, search, selectedFamily, namedOnly]);

  const groupedByChapter = useMemo(() => {
    if (!catalog) return [];
    const map = new Map<number, CatalogReactionSummary[]>();
    for (const r of filtered) {
      const arr = map.get(r.chapter_num) || [];
      arr.push(r);
      map.set(r.chapter_num, arr);
    }
    return catalog.chapters
      .filter((ch) => map.has(ch.chapter_num))
      .map((ch) => ({
        chapter: ch,
        items: map.get(ch.chapter_num) || [],
      }));
  }, [catalog, filtered]);

  async function openReaction(id: string) {
    setLoadingMech(true);
    try {
      const data = await fetchMechanism(id);
      setSelectedMech(data);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } finally {
      setLoadingMech(false);
    }
  }

  if (!catalog) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-paper-rule bg-paper-card text-sm text-ink-secondary">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigoChem" />
        正在加载《有机化学》第 9 版目录…
      </div>
    );
  }

  if (selectedMech || loadingMech) {
    return (
      <div className="space-y-4">
        <button
          type="button"
          onClick={() => setSelectedMech(null)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-paper-rule bg-paper-card px-3.5 py-1.5 text-sm font-medium text-ink-secondary transition hover:border-ink/25 hover:text-ink"
        >
          <ArrowLeft className="h-4 w-4" />
          返回教材目录
        </button>

        {loadingMech ? (
          <div className="flex h-72 items-center justify-center rounded-xl border border-paper-rule bg-paper-card text-sm text-ink-secondary">
            <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigoChem" />
            正在渲染电子推动机理…
          </div>
        ) : selectedMech ? (
          <MechanismViewer mechanism={selectedMech} />
        ) : null}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Filter Header */}
      <div className="rounded-xl border border-paper-rule bg-paper-card p-5 shadow-editorial">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="font-serif text-xl font-semibold text-ink">
              《有机化学》第 9 版（陆涛主编）核心机理目录
            </h2>
            <p className="mt-1 text-xs text-ink-secondary">
              按教材章节顺序编排，涵盖全部 13 类核心反应机理与经典人名反应
            </p>
          </div>

          <div className="relative w-full sm:w-72">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="筛选反应名、编号或试剂…"
              className="w-full rounded-lg border border-paper-rule bg-paper py-2 pl-9 pr-3 text-sm text-ink placeholder:text-ink-muted/75 focus:border-indigoChem focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigoChem/15"
            />
          </div>
        </div>

        {/* Appendix A Mechanism Family Chips */}
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-paper-rule/70 pt-3.5">
          <button
            type="button"
            onClick={() => setSelectedFamily("全部")}
            className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
              selectedFamily === "全部"
                ? "border-indigoChem bg-indigoChem-soft text-indigoChem"
                : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
            }`}
          >
            全部机理（{catalog.reactions.length}）
          </button>
          <button
            type="button"
            onClick={() => setNamedOnly((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-medium transition ${
              namedOnly
                ? "border-vermilion bg-vermilion-soft text-vermilion"
                : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
            }`}
          >
            <Bookmark className="h-3 w-3" />
            仅看命名反应（附录 B）
          </button>
          {catalog.families.map((fam) => (
            <button
              key={fam}
              type="button"
              onClick={() => setSelectedFamily(fam === selectedFamily ? "全部" : fam)}
              className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                selectedFamily === fam
                  ? "border-indigoChem bg-indigoChem-soft text-indigoChem"
                  : "border-paper-rule bg-paper text-ink-secondary hover:text-ink"
              }`}
            >
              {fam}
            </button>
          ))}
        </div>
      </div>

      {/* Chapter-by-Chapter Editorial Index */}
      {groupedByChapter.length === 0 ? (
        <div className="rounded-xl border border-paper-rule bg-paper-card py-14 text-center text-sm text-ink-muted">
          没有符合当前筛选条件的反应条目。
        </div>
      ) : (
        <div className="space-y-6">
          {groupedByChapter.map(({ chapter, items }) => (
            <section
              key={chapter.chapter_num}
              className="rounded-xl border border-paper-rule bg-paper-card shadow-editorial"
            >
              <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-paper-rule bg-paper/60 px-6 py-3.5">
                <h3 className="font-serif text-base font-semibold text-ink">{chapter.title}</h3>
                <span className="text-xs text-ink-muted">{chapter.subtitle}</span>
              </div>

              <div className="divide-y divide-paper-rule/70">
                {items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => openReaction(item.id)}
                    className="group flex w-full flex-col gap-2 px-6 py-4 text-left transition hover:bg-paper/75 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-medium text-indigoChem">
                          {item.code}
                        </span>
                        <span className="text-sm font-semibold text-ink group-hover:text-indigoChem">
                          {item.name_zh}
                        </span>
                        {item.is_named && (
                          <span className="rounded bg-vermilion-soft px-1.5 py-0.5 text-[11px] font-medium text-vermilion">
                            命名反应
                          </span>
                        )}
                      </div>
                      <p className="line-clamp-1 max-w-[68ch] text-xs text-ink-secondary">
                        {item.summary_zh}
                      </p>
                    </div>

                    <div className="flex shrink-0 items-center gap-3 text-xs text-ink-muted">
                      <span className="hidden max-w-[14rem] truncate rounded bg-paper-subtle px-2 py-0.5 md:inline-block">
                        {item.reagents}
                      </span>
                      <span className="tabular-nums">{item.step_count} 步</span>
                      <ArrowRight className="h-4 w-4 text-ink-muted transition group-hover:translate-x-0.5 group-hover:text-indigoChem" />
                    </div>
                  </button>
                ))}
              </div>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
