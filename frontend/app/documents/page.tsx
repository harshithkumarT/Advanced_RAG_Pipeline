import type { Metadata } from "next";
import DocumentsManager from "@/components/DocumentsManager";

export const metadata: Metadata = { title: "Documents · Docs Assistant" };

export default function DocumentsPage() {
  return <DocumentsManager />;
}
