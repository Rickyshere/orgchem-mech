import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const artifactToolPath =
  process.env.CODEX_ARTIFACT_TOOL_PATH ||
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
const { Presentation, PresentationFile } = await import(pathToFileURL(artifactToolPath).href);
const { buildAcademicDeck } = await import("./presentations_academic.mjs");
const { buildPublicDeck } = await import("./presentations_public.mjs");

const assetsRoot = process.env.ORGCHEM_ASSETS_ROOT || path.join(root, "out");
const figDir = path.join(assetsRoot, "paper_figures");
const visualDir = path.join(assetsRoot, "visual_audit");
const coverDir = path.join(assetsRoot, "presentations", "assets");
const outDir = path.join(root, "out", "presentations");
const draftDir = path.join(outDir, ".draft");

async function exportDeck(deck, name) {
  const draft = path.join(draftDir, `${name}_draft.pptx`);
  const montage = path.join(draftDir, `${name}_draft-montage.webp`);
  await (await PresentationFile.exportPptx(deck)).save(draft);
  const webp = await deck.export({ format: "webp", montage: true });
  await fs.writeFile(montage, new Uint8Array(await webp.arrayBuffer()));
  for (const [index, slide] of deck.slides.items.entries()) {
    const png = await deck.export({ slide, format: "png", scale: 1 });
    await fs.writeFile(
      path.join(draftDir, `${name}_draft-${String(index + 1).padStart(2, "0")}.png`),
      new Uint8Array(await png.arrayBuffer())
    );
  }
  return draft;
}

await fs.mkdir(draftDir, { recursive: true });
await fs.mkdir(outDir, { recursive: true });

const publicDeck = await buildPublicDeck(Presentation, { figDir, visualDir, coverDir });
const academicDeck = await buildAcademicDeck(Presentation, { figDir, visualDir, coverDir });

const publicDraft = await exportDeck(publicDeck, "QEM_Flow_public");
const academicDraft = await exportDeck(academicDeck, "QEM_Flow_academic");

console.log(
  JSON.stringify(
    {
      publicDraft,
      academicDraft,
      slideCounts: {
        public: publicDeck.slides.items.length,
        academic: academicDeck.slides.items.length,
      },
    },
    null,
    2
  )
);
