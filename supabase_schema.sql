-- =====================================================================
-- NOVA AI — Optional Supabase Postgres Schema (Persistent Chat History)
-- Paste this into Supabase Dashboard -> SQL Editor -> New query -> Run.
-- Protected by Row Level Security (RLS): each user ONLY sees their own chats.
-- =====================================================================

create table if not exists public.nova_conversations (
  id text primary key,
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null default 'New Conversation',
  model text not null default 'gpt-4o-mini',
  language text not null default 'auto',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_nova_conversations_user_updated
  on public.nova_conversations (user_id, updated_at desc);

create table if not exists public.nova_messages (
  id text primary key,
  conversation_id text not null references public.nova_conversations(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade,
  role text not null check (role in ('user', 'assistant', 'system')),
  content text not null,
  language text not null default 'auto',
  model text,
  created_at timestamptz not null default now()
);

create index if not exists idx_nova_messages_conv_created
  on public.nova_messages (conversation_id, created_at asc);

alter table public.nova_conversations enable row level security;
alter table public.nova_messages enable row level security;

drop policy if exists "Users manage own conversations" on public.nova_conversations;
create policy "Users manage own conversations"
  on public.nova_conversations
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

drop policy if exists "Users manage own messages" on public.nova_messages;
create policy "Users manage own messages"
  on public.nova_messages
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);
