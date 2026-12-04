// Downloads the embedding model into ./models before `next build`, so it ships inside the
// serverless function instead of being fetched from Hugging Face on every cold start.
import fs from "fs";
import path from "path";

const MODEL = "Xenova/multilingual-e5-small";
const FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"];
const dir = path.join(process.cwd(), "models", MODEL);

for (const f of FILES) {
  const dest = path.join(dir, f);
  if (fs.existsSync(dest) && fs.statSync(dest).size > 0) continue;
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const res = await fetch(`https://huggingface.co/${MODEL}/resolve/main/${f}`);
  if (!res.ok) throw new Error(`Download failed for ${f}: ${res.status}`);
  fs.writeFileSync(dest, Buffer.from(await res.arrayBuffer()));
  console.log(`  fetched ${f} (${(fs.statSync(dest).size / 1e6).toFixed(1)} MB)`);
}
console.log(`✓ model ready in models/${MODEL}`);
