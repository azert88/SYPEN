"use client";
import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import CaseView from "@/components/CaseView";
import { Loading, Unavailable } from "@/components/ui";

function Page() {
  const id = useSearchParams().get("id");
  if (!id) return <Unavailable reason="No case was chosen: open one from the alerts or from Cases." />;
  return <CaseView id={id} />;
}
export default function CasePage() { return <Suspense fallback={<Loading />}><Page /></Suspense>; }
