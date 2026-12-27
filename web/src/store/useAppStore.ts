import { create } from "zustand";

export type WorkspaceTab = "command" | "intake" | "traces";

export interface CitationSelection {
  turn_id: string;
  start: number;
  end: number;
  quote: string;
  factLabel?: string;
}

interface AppState {
  activeTab: WorkspaceTab;
  activeIncidentId: string | null;
  activeConversationId: string | null;
  activeLeafId: string | null;
  selectedTraceId: string | null;
  selectedCitation: CitationSelection | null;
  dossierOpen: boolean;

  setActiveTab: (tab: WorkspaceTab) => void;
  setActiveIncidentId: (id: string | null) => void;
  setActiveConversation: (convId: string | null, leafId?: string | null) => void;
  setActiveLeafId: (leafId: string | null) => void;
  openTrace: (traceId: string) => void;
  setSelectedCitation: (citation: CitationSelection | null) => void;
  toggleDossier: () => void;
  jumpToIncidentCommand: (incidentId: string) => void;
}

export const useAppStore = create<AppState>((set) => ({
  activeTab: "command",
  activeIncidentId: "INC_SYN_2026_0001",
  activeConversationId: null,
  activeLeafId: null,
  selectedTraceId: null,
  selectedCitation: null,
  dossierOpen: true,

  setActiveTab: (activeTab) => set({ activeTab }),
  setActiveIncidentId: (activeIncidentId) => set({ activeIncidentId }),
  setActiveConversation: (activeConversationId, activeLeafId = null) =>
    set({ activeConversationId, activeLeafId }),
  setActiveLeafId: (activeLeafId) => set({ activeLeafId }),
  openTrace: (selectedTraceId) => set({ selectedTraceId, activeTab: "traces" }),
  setSelectedCitation: (selectedCitation) => set({ selectedCitation }),
  toggleDossier: () => set((s) => ({ dossierOpen: !s.dossierOpen })),
  jumpToIncidentCommand: (incidentId) =>
    set({
      activeIncidentId: incidentId,
      activeTab: "command",
      dossierOpen: true,
    }),
}));
