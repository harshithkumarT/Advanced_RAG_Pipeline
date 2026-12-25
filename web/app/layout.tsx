import type { Metadata, Viewport } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Docs Assistant",
  description: "Ask questions about company documents and get answers with checked citations.",
};

export const viewport: Viewport = { width: "device-width", initialScale: 1 };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>
        <header className="topbar">
          <Link href="/" className="brand">
            Docs Assistant
          </Link>
          <nav aria-label="Main">
            <Link href="/">Ask</Link>
            <Link href="/documents">Documents</Link>
          </nav>
        </header>
        {children}
      </body>
    </html>
  );
}
