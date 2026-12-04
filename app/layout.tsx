import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "GraphRAG vs Vector RAG",
  description: "The same question, the same corpus, the same context budget — retrieved two ways. A side-by-side comparison with a reproducible benchmark.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
