"use client";

import { useState, useEffect } from "react";
import { Sparkles, Terminal, Activity, CheckCircle2, XCircle, ChevronRight, Loader2 } from "lucide-react";
import axios from "axios";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

// Types
interface Project {
  id: string;
  prompt: string;
  status: string;
  current_phase: string;
  total_cost_usd: number;
  created_at: string;
}

export default function HomePage() {
  const [prompt, setPrompt] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [projects, setProjects] = useState<Project[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  // Note: For a real app, you would have Auth and pass Bearer tokens.
  // We mock the API call here to demonstrate integration structure.
  
  const fetchProjects = async () => {
    try {
      setIsLoading(true);
      // const res = await axios.get(`${API_URL}/projects`, { headers: { Authorization: `Bearer ${token}` } });
      // setProjects(res.data.items);
      
      // Mock Data for Demo
      setProjects([
        {
          id: "mock-1234-abcd",
          prompt: "A personal finance dashboard with real-time stock quotes",
          status: "REVIEWING",
          current_phase: "review_council",
          total_cost_usd: 0.12,
          created_at: new Date().toISOString(),
        }
      ]);
    } catch (error) {
      console.error("Failed to fetch projects", error);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchProjects();
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim()) return;

    setIsSubmitting(true);
    try {
      // await axios.post(`${API_URL}/projects`, { prompt }, { headers: { Authorization: `Bearer ${token}` } });
      setPrompt("");
      await fetchProjects();
    } catch (error) {
      console.error("Failed to create project", error);
    } finally {
      setIsSubmitting(false);
    }
  };

  const getStatusColor = (status: string) => {
    switch(status) {
      case "COMPLETE": return "text-emerald-400";
      case "FAILED": return "text-rose-400";
      case "SUBMITTED": return "text-blue-400";
      default: return "text-amber-400";
    }
  };

  return (
    <div className="min-h-screen p-8 md:p-16 max-w-6xl mx-auto space-y-12">
      {/* Header */}
      <header className="text-center space-y-4 pt-10">
        <div className="inline-flex items-center justify-center p-3 rounded-2xl bg-primary/20 text-primary mb-2">
          <Terminal size={32} strokeWidth={2} />
        </div>
        <h1 className="text-4xl md:text-5xl font-bold tracking-tight text-gradient">
          Autonomous Software Engineering
        </h1>
        <p className="text-muted text-lg max-w-2xl mx-auto">
          Describe your application in plain English. Our Swarm of 13 AI agents will architect, build, review, test, and deploy it end-to-end.
        </p>
      </header>

      {/* Submission Form */}
      <section className="glass rounded-2xl p-6 md:p-8 shadow-2xl shadow-primary/5">
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <label htmlFor="prompt" className="text-sm font-medium text-gray-300 flex items-center gap-2">
              <Sparkles size={16} className="text-primary" />
              Project Requirements
            </label>
            <textarea
              id="prompt"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="E.g., I need a real-time collaborative markdown editor using Next.js, WebSockets, and Redis..."
              className="w-full min-h-[160px] p-4 bg-background/50 border border-border rounded-xl focus:ring-2 focus:ring-primary/50 focus:border-primary outline-none transition-all resize-y text-gray-100 placeholder:text-gray-600"
              required
            />
          </div>
          <div className="flex justify-end">
            <button
              type="submit"
              disabled={isSubmitting || !prompt.trim()}
              className="flex items-center gap-2 px-6 py-3 rounded-xl bg-gradient-to-r from-primary to-secondary hover:opacity-90 transition-opacity font-semibold shadow-lg shadow-primary/25 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {isSubmitting ? <Loader2 className="animate-spin" size={20} /> : <Sparkles size={20} />}
              Generate Application
            </button>
          </div>
        </form>
      </section>

      {/* Projects List */}
      <section className="space-y-6">
        <div className="flex items-center gap-2">
          <Activity size={20} className="text-secondary" />
          <h2 className="text-2xl font-semibold">Active Projects</h2>
        </div>

        {isLoading ? (
          <div className="flex justify-center p-12">
            <Loader2 className="animate-spin text-primary" size={32} />
          </div>
        ) : projects.length === 0 ? (
          <div className="glass rounded-2xl p-12 text-center text-muted">
            <p>No projects found. Submit your first prompt above.</p>
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {projects.map((project) => (
              <div key={project.id} className="glass-card group cursor-pointer flex flex-col gap-4 relative overflow-hidden">
                <div className="absolute top-0 left-0 w-1 h-full bg-gradient-to-b from-primary to-secondary opacity-50" />
                
                <div className="flex justify-between items-start">
                  <h3 className="font-medium text-lg line-clamp-2 pr-8">{project.prompt}</h3>
                  <ChevronRight size={20} className="text-muted group-hover:text-primary transition-colors absolute right-6 top-6" />
                </div>
                
                <div className="flex items-center justify-between text-sm mt-auto pt-4 border-t border-border/50">
                  <div className="flex items-center gap-2">
                    <span className="relative flex h-3 w-3">
                      {project.status !== "COMPLETE" && project.status !== "FAILED" && (
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-amber-400 opacity-75"></span>
                      )}
                      <span className={`relative inline-flex rounded-full h-3 w-3 ${
                        project.status === 'COMPLETE' ? 'bg-emerald-500' :
                        project.status === 'FAILED' ? 'bg-rose-500' : 'bg-amber-500'
                      }`}></span>
                    </span>
                    <span className={`font-medium ${getStatusColor(project.status)}`}>
                      {project.status.replace("_", " ")}
                    </span>
                    <span className="text-muted ml-2">({project.current_phase})</span>
                  </div>
                  <div className="text-muted font-mono bg-background/50 px-2 py-1 rounded">
                    ${project.total_cost_usd.toFixed(2)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
