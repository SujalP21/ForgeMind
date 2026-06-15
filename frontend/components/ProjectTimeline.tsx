/**
 * ProjectTimeline — displays the pipeline progress for a project.
 * Shows each phase with status indicators and timing.
 */

interface TimelineStep {
  phase: string;
  status: "pending" | "active" | "completed" | "failed";
  startedAt?: string;
  completedAt?: string;
}

interface ProjectTimelineProps {
  steps: TimelineStep[];
}

export default function ProjectTimeline({ steps }: ProjectTimelineProps) {
  const statusIcons: Record<string, string> = {
    pending: "○",
    active: "◉",
    completed: "●",
    failed: "✕",
  };

  const statusColors: Record<string, string> = {
    pending: "#9898b0",
    active: "#ffab40",
    completed: "#00e676",
    failed: "#ff5252",
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
      {steps.map((step, index) => (
        <div key={index} style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
          <span style={{ color: statusColors[step.status], fontSize: "1.2rem" }}>
            {statusIcons[step.status]}
          </span>
          <span style={{ color: step.status === "pending" ? "#9898b0" : "#e8e8f0" }}>
            {step.phase}
          </span>
        </div>
      ))}
    </div>
  );
}
