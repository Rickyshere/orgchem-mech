import path from "node:path";
import fs from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const skillDir =
  process.env.CODEX_PRESENTATIONS_SKILL_DIR ||
  "C:/Users/Ricky的工作站/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations";
const helper = await import(pathToFileURL(path.join(skillDir, "container_tools", "artifact_tool_utils.mjs")).href);
const { finalizePresentation } = helper;
const workspaceDir = root;
const draftDir = path.join(root, "out", "presentations", ".draft");
const finalDir = path.join(root, "out", "presentations");
const reportDir = path.join(root, "out", "tmp", "presentations_validation");
await fs.mkdir(reportDir, { recursive: true });
const pythonExecutable =
  process.env.ORGCHEM_PYTHON ||
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe";
process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES =
  process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES ||
  "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules";
const expectedSlideSizeEmu = "12192000,6858000";

async function finalize(name, count, chartSlides, chartSources) {
  const candidatePath = path.join(draftDir, `${name}_draft.pptx`);
  const finalPath = path.join(finalDir, `${name}.pptx`);
  const reportPath = path.join(reportDir, `${name}.validation.json`);
  await fs.rm(finalPath, { force: true });
  await fs.rm(reportPath, { force: true });
  const requirements = {
    requestedContentSlideCount: count - 1,
    requiredNativeTableOwnerSlides: [],
    requiredNativeChartOwnerSlides: chartSlides,
    layoutArgs: ["--cover-role", "cover"],
    fontPolicy: { basis: "default" },
  };
  const result = await finalizePresentation({
    ...requirements,
    workspaceDir,
    candidatePath,
    finalPath,
    pythonExecutable,
    integrityValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(skillDir, "container_tools", "inspect_presentation_layout_geometry.py"),
    layoutArgs: ["--expected-slide-size-emu", expectedSlideSizeEmu, "--validate-bullet-geometry", ...requirements.layoutArgs],
    requiredNativeChartOwnerSlides: chartSlides,
    requiredNativeTableOwnerSlides: [],
    materializeLiteralChartWorkbooks: true,
    chartSources,
    fontPolicy: requirements.fontPolicy,
    verifyArtifactToolImport: true,
    receiptPath: reportPath,
  });
  return { name, finalPath, reportPath, result };
}

const results = [
  await finalize("QEM_Flow_public", 9, [6], {
    "ppt/slides/charts/chart1.xml":
      "Source: QEM_Flow_Dual_Track_Paper.md (Table 1: Rule baseline 5.12%, M7 17.68%) and data/rsi_logs/error_analysis_phase3_dev918_det.md (n=918: Top-1 53.38%, Top-4 69.72%, Pool 73.75%).",
  }),
  await finalize("QEM_Flow_academic", 11, [6, 8], {
    "ppt/slides/charts/chart1.xml":
      "Source: QEM_Flow_Dual_Track_Paper.md Table 1 & section 4.1 (5 suites n=918, 3-seed mean: M0 5.12%, M3 12.96%, M4 11.87%, M5 17.10%, M6 15.80%, M7 17.68%).",
    "ppt/slides/charts/chart2.xml":
      "Source: data/rsi_logs/error_analysis_phase3_dev918_det.md (Per-reaction-family Top-1 accuracy on phase3_dev918_det n=918).",
  }),
];
console.log(JSON.stringify(results, null, 2));
