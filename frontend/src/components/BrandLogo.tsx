import React from "react";
import type { RiskCategory } from "../types/api";

export const FinintelLogo: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  return (
    <div className="flex items-center gap-3 select-none">
      {/* Vector recreation of the FININTEL viewfinder F mark for razor-sharp glass rendering */}
      <svg
        width="36"
        height="36"
        viewBox="0 0 64 64"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="shrink-0"
        aria-label="FININTEL Logo"
      >
        {/* Outer corner brackets */}
        <path d="M8 22V12C8 9.79086 9.79086 8 12 8H22" stroke="#0A4F55" strokeWidth="3.2" strokeLinecap="round" />
        <path d="M42 8H52C54.2091 8 56 9.79086 56 12V22" stroke="#0A4F55" strokeWidth="3.2" strokeLinecap="round" />
        <path d="M56 42V52C56 54.2091 54.2091 56 52 56H42" stroke="#0A4F55" strokeWidth="3.2" strokeLinecap="round" />
        <path d="M22 56H12C9.79086 56 8 54.2091 8 52V42" stroke="#0A4F55" strokeWidth="3.2" strokeLinecap="round" />
        {/* Upper teal ribbon */}
        <path
          d="M19 35V24.5C19 20.9 21.8 18 25.4 18H45L39.5 24.5H27.2C26 24.5 25 25.5 25 26.7V30L19 35Z"
          fill="#0A4F55"
        />
        {/* Lower slate-teal ribbon */}
        <path
          d="M19 46V38.5L26 32.5H41L36.5 38H26.5C25.6 38 25 38.7 25 39.6V46H19Z"
          fill="#88AEB3"
        />
      </svg>

      {!compact && (
        <div className="flex items-center gap-2.5">
          <span className="h-5 w-[1.5px] bg-[#0A4F55]/30" />
          <div className="leading-none tracking-[0.18em] text-[17px] font-bold">
            <span className="text-[#0A4F55]">FIN</span>
            <span className="text-[#88AEB3] font-semibold">INTEL</span>
          </div>
        </div>
      )}
    </div>
  );
};

export const RiskBadge: React.FC<{ category?: RiskCategory | string | null; score?: number | null }> = ({
  category,
  score,
}) => {
  const cat = (category || "LOW").toUpperCase();
  const styles =
    cat === "HIGH"
      ? "bg-red-500/12 text-red-700 border-red-500/25"
      : cat === "MEDIUM"
      ? "bg-amber-500/12 text-amber-700 border-amber-500/25"
      : "bg-emerald-500/12 text-emerald-700 border-emerald-500/25";

  const dot =
    cat === "HIGH" ? "bg-red-600" : cat === "MEDIUM" ? "bg-amber-500" : "bg-emerald-600";

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border tabular-nums ${styles}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${dot}`} />
      <span>{cat}</span>
      {score !== undefined && score !== null && <span className="opacity-80">· {score.toFixed(1)}</span>}
    </span>
  );
};

export const GlassCard: React.FC<{
  children: React.ReactNode;
  className?: string;
}> = ({ children, className = "" }) => (
  <div className={`glass-panel p-5 ${className}`}>{children}</div>
);

export const StatCard: React.FC<{
  label: string;
  value: string | number;
  sublabel?: string;
  tone?: "default" | "good" | "warn" | "danger";
  icon?: React.ReactNode;
}> = ({ label, value, sublabel, tone = "default", icon }) => {
  const accent =
    tone === "danger"
      ? "text-red-600"
      : tone === "warn"
      ? "text-amber-600"
      : tone === "good"
      ? "text-emerald-600"
      : "text-[#0A4F55]";

  return (
    <div className="glass-panel p-5 flex items-start justify-between gap-3 transition-colors hover:bg-white/85">
      <div className="min-w-0">
        <p className="text-xs font-medium uppercase tracking-wider text-[#0F292E]/55">{label}</p>
        <p className={`mt-2 text-2xl font-semibold tabular-nums tracking-tight ${accent}`}>
          {value}
        </p>
        {sublabel && <p className="mt-1 text-xs text-[#0F292E]/60 truncate">{sublabel}</p>}
      </div>
      {icon && (
        <div className="p-2.5 rounded-xl bg-[#0A4F55]/8 text-[#0A4F55] shrink-0">{icon}</div>
      )}
    </div>
  );
};

export const EmptyDataBanner: React.FC<{
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
  busy?: boolean;
}> = ({ title, description, actionLabel, onAction, busy }) => (
  <div className="glass-panel p-8 text-center max-w-xl mx-auto my-6">
    <h3 className="text-base font-semibold text-[#0F292E]">{title}</h3>
    <p className="mt-2 text-sm text-[#0F292E]/65">{description}</p>
    {actionLabel && onAction && (
      <button
        type="button"
        disabled={busy}
        onClick={onAction}
        className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#0A4F55] text-white text-sm font-medium hover:bg-[#07393E] disabled:opacity-50 transition"
      >
        {busy ? "Processing..." : actionLabel}
      </button>
    )}
  </div>
);

export function formatUSD(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: val >= 1000 ? 0 : 2,
  }).format(val);
}
