import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "TeachForge — Train Your Own AI Classifier in Your Browser",
  description: "Teach a computer your own categories in under a minute: draw examples, train a few-shot k-NN classifier, and watch it recognise new drawings live. 100% in-browser, no API keys.",
  keywords: ["train AI classifier browser", "few-shot learning demo", "k-nearest neighbours", "teachable machine alternative", "machine learning playground"],
  openGraph: { title: "TeachForge — Train Your Own AI", description: "Draw examples, train a classifier, test it live — nothing is uploaded.", type: "website" },
};
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body className="bg-slate-950 text-slate-100 antialiased">{children}</body></html>);
}
