import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "Gemma Research Atlas",
  description: "A live, evidence-first research atlas for the Gemma model family. Explore architectures, tensors, documents, experiments and findings.",
  robots: { index: true, follow: true },
};
export default function RootLayout({ children }: Readonly<{children: React.ReactNode}>) {
  return <html lang="en"><body>{children}</body></html>;
}
