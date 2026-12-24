import { initOCR } from "./ocr";
import { parallelTasks } from "./inference-scheduling";

/** The caller opens its gallery first. OCR-only startup never opens a database. */
export async function loadAnalysisModels(modelsDir: string, vision: boolean): Promise<void> {
  await parallelTasks([
    () => initOCR(modelsDir),
    async () => {
      if (!vision) return;
      const { loadModels } = await import("./inference");
      const { prepareFaceVerifier } = await import("./analyze");
      await loadModels(modelsDir);
      await prepareFaceVerifier();
    },
  ], 2);
}
