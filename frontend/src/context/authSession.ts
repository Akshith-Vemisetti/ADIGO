import { refreshSession } from '@/api/auth';
import type { User } from '@/types/auth';

export interface AuthSnapshot {
  accessToken: string | null;
  user: User | null;
  isRestoring: boolean;
}

type AuthListener = (snapshot: AuthSnapshot) => void;
type ClearCallback = () => void;

class AuthSessionCoordinator {
  private accessToken: string | null = null;
  private user: User | null = null;
  private isRestoring = true;
  private generation = 0;
  private inFlightRefresh: Promise<string | null> | null = null;
  private listeners = new Set<AuthListener>();
  private onClearedCallbacks = new Set<ClearCallback>();

  public getSnapshot(): AuthSnapshot {
    return {
      accessToken: this.accessToken,
      user: this.user,
      isRestoring: this.isRestoring,
    };
  }

  public getAccessToken(): string | null {
    return this.accessToken;
  }

  public subscribe(listener: AuthListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  public onSessionCleared(callback: ClearCallback): () => void {
    this.onClearedCallbacks.add(callback);
    return () => {
      this.onClearedCallbacks.delete(callback);
    };
  }

  private emit(): void {
    const snapshot = this.getSnapshot();
    for (const listener of this.listeners) {
      listener(snapshot);
    }
  }

  private notifyCleared(): void {
    for (const callback of this.onClearedCallbacks) {
      callback();
    }
  }

  public setSession(token: string, nextUser: User): void {
    this.generation += 1;
    this.accessToken = token;
    this.user = nextUser;
    this.isRestoring = false;
    this.emit();
  }

  public clearSession(): void {
    this.generation += 1;
    this.accessToken = null;
    this.user = null;
    this.isRestoring = false;
    this.notifyCleared();
    this.emit();
  }

  public refreshAccessToken(): Promise<string | null> {
    if (this.inFlightRefresh) {
      return this.inFlightRefresh;
    }

    const startGeneration = this.generation;
    const promise = (async (): Promise<string | null> => {
      try {
        const response = await refreshSession();
        if (this.generation !== startGeneration) {
          return null;
        }
        this.generation += 1;
        this.accessToken = response.access_token;
        this.user = response.user;
        this.emit();
        return response.access_token;
      } catch {
        if (this.generation === startGeneration) {
          this.generation += 1;
          this.accessToken = null;
          this.user = null;
          this.notifyCleared();
          this.emit();
        }
        return null;
      } finally {
        this.inFlightRefresh = null;
      }
    })();

    this.inFlightRefresh = promise;
    return promise;
  }

  public async restoreSession(): Promise<void> {
    if (this.accessToken && this.user) {
      if (this.isRestoring) {
        this.isRestoring = false;
        this.emit();
      }
      return;
    }

    if (!this.isRestoring) {
      this.isRestoring = true;
      this.emit();
    }

    try {
      await this.refreshAccessToken();
    } finally {
      this.isRestoring = false;
      this.emit();
    }
  }

  public resetForTests(): void {
    this.generation += 1;
    this.accessToken = null;
    this.user = null;
    this.isRestoring = true;
    this.inFlightRefresh = null;
    this.emit();
  }
}

export const authSession = new AuthSessionCoordinator();
