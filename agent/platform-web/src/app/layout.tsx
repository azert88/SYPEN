import type { Metadata } from "next";
import type { ReactNode } from "react";
import "@fontsource-variable/inter";
import "./globals.css";
import Providers from "@/components/Providers";

export const metadata: Metadata = {
  title: "SYPEN",
  description: "SYPEN: a trust layer for a smart-metered neighbourhood. STEG operator, technical manager and customer spaces.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body><Providers>{children}</Providers></body>
    </html>
  );
}
