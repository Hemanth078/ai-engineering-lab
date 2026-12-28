import React, { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  BrainCircuit,
  Cpu,
  LayoutDashboard,
  LogOut,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import { useAuth } from "../hooks/useAuth";
import { api } from "../services/api";
import type { HealthResponse } from "../types/api";
import { Badge } from "../components/UI";

const navItems = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/trustlens", label: "TrustLens AI", subtitle: "Evidence RAG", icon: ShieldCheck, end: false },
  { to: "/cortex", label: "CortexAI", subtitle: "Multi-Agent", icon: BrainCircuit, end: false },
  { to: "/sentinel", label: "Prod Sentinel", subtitle: "ML Incidents", icon: Activity, end: false },
];

export const DashboardLayout: React.FC = () => {
  const { user, logout } = useAuth();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const SidebarContent = () => (
    <div className="flex h-full flex-col justify-between bg-navy-900 border-r border-slate-800/80 px-3 py-5">
      <div>
        <div className="flex items-center gap-2.5 px-3 pb-6 border-b border-slate-800/80">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 border border-sky-500/30 text-sky-400">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-slate-100">AI Engineering Lab</p>
            <p className="text-[11px] text-slate-400">Portfolio Platform</p>
          </div>
        </div>

        <nav className="mt-5 space-y-1.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition-colors ${
                    isActive
                      ? "bg-sky-500/15 text-sky-300 border border-sky-500/30 font-medium"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <div className="flex flex-col">
                  <span>{item.label}</span>
                  {item.subtitle && <span className="text-[10px] text-slate-500">{item.subtitle}</span>}
                </div>
              </NavLink>
            );
          })}
        </nav>
      </div>

      <div className="space-y-3 border-t border-slate-800/80 pt-4 px-2">
        <div className="rounded-lg border border-slate-800 bg-navy-950/70 p-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">API Status</span>
            <Badge variant={health?.status === "ok" ? "success" : "warning"}>
              {health?.status === "ok" ? "Online" : "Checking"}
            </Badge>
          </div>
          <p className="mt-1.5 truncate text-[11px] text-slate-500">
            Mode: {health?.llm_provider || "deterministic_demo"}
          </p>
        </div>

        <div className="flex items-center justify-between gap-2 rounded-lg bg-slate-900/80 px-2.5 py-2 border border-slate-800">
          <div className="min-w-0">
            <p className="truncate text-xs font-medium text-slate-200">{user?.username}</p>
            <p className="text-[11px] uppercase tracking-wider text-sky-400">{user?.role}</p>
          </div>
          <button
            onClick={logout}
            title="Sign out"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-300"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-navy-950 text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block">
        <div className="sticky top-0 h-screen">
          <SidebarContent />
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <div className="relative z-10 w-64">
            <SidebarContent />
            <button
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded p-1 text-slate-400 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>
      )}

      <div className="flex flex-1 flex-col min-w-0">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-800/80 bg-navy-950/90 px-4 py-3 backdrop-blur lg:px-8">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-800 p-1.5 text-slate-300 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-xs font-mono text-slate-400">
              ENVIRONMENT: <span className="text-slate-200">{health?.environment || "development"}</span>
            </span>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span className="hidden sm:inline">Embeddings:</span>
            <Badge variant="info">{health?.embedding_backend || "hash_dense_384"}</Badge>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 lg:px-8">
          <div className="mx-auto max-w-7xl">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
};
