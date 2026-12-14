import { AppShell } from "@/components/shell/AppShell";
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Model Rampage — Zero-Shot Specialist Workbench",
  description: "Non-LLM foundation models orchestrated via conversational concierge.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="h-screen overflow-hidden antialiased"><AppShell>{children}</AppShell></body>
    </html>
  );
}
