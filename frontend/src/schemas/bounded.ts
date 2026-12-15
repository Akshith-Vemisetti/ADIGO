import { z } from 'zod';

/**
 * Bounded Zod 4 schemas aligned with ADIGO backend limits.
 * Note: Frontend bounds complement, and never replace, server-side validation.
 */

export const envConfigSchema = z.object({
  apiBaseUrl: z.string().trim().min(1).max(512),
});

export const questionInputSchema = z
  .string()
  .trim()
  .min(1, 'Please enter a question.')
  .max(4000, 'Question must be 4000 characters or fewer.');

export const selectedDocumentIdsSchema = z
  .array(z.string().trim().min(1).max(128))
  .max(200, 'Selected document filter exceeds maximum allowed count.');

export const citationItemSchema = z.object({
  citation_id: z.number().int().min(1).max(64),
  document_id: z.string().min(1).max(128),
  document_name: z.string().min(1).max(512),
});

export const citationListSchema = z.array(citationItemSchema).max(64);

export const conversationSummarySchema = z.object({
  id: z.string().min(1).max(128),
  collection_id: z.string().min(1).max(128),
  title: z.string().max(256),
  provider: z.enum(['groq', 'gemini']),
  model: z.string().min(1).max(128),
  selected_document_ids: selectedDocumentIdsSchema,
});

export const conversationListResponseSchema = z.object({
  items: z.array(conversationSummarySchema).max(100),
});

export const chatMessageSchema = z.object({
  id: z.string().min(1).max(128),
  role: z.enum(['user', 'assistant']),
  content: z.string().max(50000),
  citations: citationListSchema,
});

export const messageListResponseSchema = z.object({
  items: z.array(chatMessageSchema).max(100),
});
