import { Cpu } from 'lucide-react';
import { useState } from 'react';

import { Button } from '@/components/ui/button';
import { Dialog } from '@/components/ui/dialog';
import type { LLMModelInfo, LLMProviderId } from '@/types/chat';

interface ModelSelectorProps {
  models: LLMModelInfo[];
  selectedProvider: LLMProviderId;
  selectedModel: string;
  isStreaming: boolean;
  disabled?: boolean;
  onSelectModel: (provider: LLMProviderId, model: string) => void;
}

function modelLabel(item: LLMModelInfo): string {
  const shortDesc =
    item.provider === 'groq' ? 'Fast, strong general answers' : 'Efficient alternative';
  return `${item.display_name} (${item.provider_name} · Cloud · ${shortDesc})`;
}

export function ModelSelector({
  models,
  selectedProvider,
  selectedModel,
  isStreaming,
  disabled = false,
  onSelectModel,
}: ModelSelectorProps) {
  const [pendingSwitch, setPendingSwitch] = useState<LLMModelInfo | null>(null);

  const currentKey = `${selectedProvider}:${selectedModel}`;

  const handleChange = (nextKey: string) => {
    const matched = models.find((item) => `${item.provider}:${item.model}` === nextKey);
    if (!matched || !matched.configured) {
      return;
    }
    if (matched.provider === selectedProvider && matched.model === selectedModel) {
      return;
    }
    if (isStreaming) {
      setPendingSwitch(matched);
      return;
    }
    onSelectModel(matched.provider, matched.model);
  };

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-2">
        <Cpu className="h-3.5 w-3.5 shrink-0 text-primary" />
        <label htmlFor="chat-model-select" className="text-xs font-medium text-muted-foreground">
          Model
        </label>
        <select
          id="chat-model-select"
          aria-label="Select LLM model"
          data-testid="model-selector"
          value={currentKey}
          disabled={disabled || models.length === 0}
          onChange={(event) => {
            handleChange(event.target.value);
          }}
          className="h-8 max-w-full rounded-lg border border-border bg-background px-2.5 text-xs font-medium text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-60"
        >
          {models.map((item) => {
            const key = `${item.provider}:${item.model}`;
            return (
              <option key={key} value={key} disabled={!item.configured}>
                {modelLabel(item)}
                {item.configured ? '' : ' — Not configured'}
              </option>
            );
          })}
        </select>
      </div>
      <p className="text-[11px] text-muted-foreground">
        Retrieved excerpts are sent to the selected cloud provider for answer generation.
      </p>

      <Dialog
        open={Boolean(pendingSwitch)}
        onClose={() => {
          setPendingSwitch(null);
        }}
        title="Switch model during generation?"
        description="Changing the model now applies to future messages once you confirm."
      >
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">
            Switch future responses to{' '}
            <span className="font-semibold text-foreground">{pendingSwitch?.display_name}</span> (
            {pendingSwitch?.provider_name})? Existing messages keep their original metadata.
          </p>
          <div className="flex justify-end gap-2">
            <Button
              variant="outline"
              onClick={() => {
                setPendingSwitch(null);
              }}
            >
              Keep current
            </Button>
            <Button
              onClick={() => {
                if (pendingSwitch) {
                  onSelectModel(pendingSwitch.provider, pendingSwitch.model);
                }
                setPendingSwitch(null);
              }}
            >
              Switch model
            </Button>
          </div>
        </div>
      </Dialog>
    </div>
  );
}
