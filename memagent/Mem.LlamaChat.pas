unit Mem.LlamaChat;

(* Chat generation on a llama.cpp model, shared by the in-process engine
   (Mem.Engine.Llama) and the in-process trainer (Mem.Train), which uses it
   for the anchor answers and the recall probes.

   Generation mirrors trainer/memlib.generate: the model's own chat template,
   greedy decoding at temperature 0 (top-p 0.9 sampling otherwise), and an
   HF-style repetition penalty of 1.1 over prompt and reply. Each call starts
   from an empty KV cache. *)

{$I memagent.inc}

interface

uses
  SysUtils, Classes, Math, Mem.Json, Mem.Config, Mem.Llama, Mem.Compat;

type
  ELlama = class(Exception);
  TTextEvent = procedure(const AText: string) of object;
  TLlamaAdapters = array of PLlamaAdapter;

  TLlamaChat = class
  private
    FModel: PLlamaModel;
    FCtx: PLlamaContext;
    FVocab: PLlamaVocab;
    FTemplate: string;
    FScale: Single;
    (* a reasoning model, from its chat template: 'think' (Qwen3 family: <think>
       blocks), 'harmony' (gpt-oss: analysis and final channels), '' otherwise.
       memagent answers with reasoning off: a recalled fact is short, the probes
       read the start of the answer, and a CPU or a small card cannot afford the
       thinking tokens. Every assistant turn opens on the answer itself: an empty
       <think></think> (what enable_thinking=False renders), or the final channel. *)
    FReasoning: string;
    (* a chat format llama.cpp's built-in templates do not know, rendered here:
       'gemma4' (<|turn>role ... <turn|>, from the template's own text) *)
    FFormat: string;
    function RenderGemma4(AMessages: TJSONArray; AAddAssistant: Boolean): string;
    { the token's UTF-8 bytes: a token can end inside a character }
    function Piece(AToken: TLlamaToken): UTF8String;
    function NewSampler(ATemperature: Double; ANCtx: Integer): PLlamaSampler;
  public
    { a context of ANCtx tokens on AModel (not owned) }
    constructor Create(AModel: PLlamaModel; ANCtx, AThreads: Integer);
    destructor Destroy; override;
    (* AMessages: [{"role": .., "content": ..}]; AAddAssistant opens the reply turn *)
    function Prompt(AMessages: TJSONArray; AAddAssistant: Boolean = True): string;
    function Tokenize(const AText: string): TLlamaTokens;
    { AAdapter = nil: the base model alone }
    function Generate(AMessages: TJSONArray; AAdapter: PLlamaAdapter; AMaxNewTokens: Integer;
      ATemperature: Double; AOnToken: TTextEvent = nil): string;
    { the adapters apply together, each at scale 1 (deep and fast memory tiers) }
    function GenerateWith(AMessages: TJSONArray; const AAdapters: TLlamaAdapters; AMaxNewTokens: Integer;
      ATemperature: Double; AOnToken: TTextEvent = nil): string;
    property Model: PLlamaModel read FModel;
    property Context: PLlamaContext read FCtx;
    property Reasoning: string read FReasoning;
  end;

{ AText without a leading <think>...</think> block }
function StripThinking(const AText: string): string;

{ loads the library, routes llama.cpp's log to data/logs/llama.log, inits the
  backend; safe to call more than once and from any thread }
procedure LlamaSetup(ACfg: TMemConfig);
{ AGpu < 0: CPU; else all layers (or AGpuLayers) on that device alone }
function LlamaLoadModel(const APath: string; AGpu, AGpuLayers: Integer): PLlamaModel;
{ gives back a model from LlamaLoadModel: freed when its last user gives it back }
procedure LlamaFreeModel(AModel: PLlamaModel);
{ how many users hold this model (LlamaLoadModel), 0 for one it did not load }
function LlamaModelUsers(AModel: PLlamaModel): Integer;
{ all cores but one when AThreads <= 0 }
function LlamaThreads(AThreads: Integer): Integer;
(* a [{"role": .., "content": ..}, ...] array from role/content pairs *)
function ChatMessages(const APairs: array of string): TJSONArray;

implementation


uses
  Mem.Text;

var
  GLog: TextFile;
  GLogOpen: Boolean;
  GLock: TRTLCriticalSection;
  (* training through the quantized weights on the CPU (train_base = model, a CPU
     trainer): llama.cpp's CPU repacking rearranges quantized weights into a layout
     only its matrix multiply reads, so the backward pass (OUT_PROD) would find no
     backend for them. Such a model loads without the repack buffers. *)
  GNoRepack: Boolean = False;
  (* [llama] kv_cache = q8_0: the chat context keeps keys and values in 8 bits, half the
     memory of f16 (Qwen3-0.6B: 112 KB a token, 448 MB at 4,096 tokens, in f16). A
     quantized V needs flash attention, so it is switched on with it. Training builds
     its own graph and keeps no cache. *)
  GKvQ8: Boolean = False;

procedure LogCallback(ALevel: Int32; AText: PAnsiChar; AUserData: Pointer); cdecl;
begin
  { llama.cpp is chatty on stderr; keep it in data/logs/llama.log like worker.log.
    The trainer thread logs too, hence the lock. }
  if not GLogOpen or (AText = nil) then
    Exit;
  EnterCriticalSection(GLock);
  try
    Write(GLog, FromUtf8(AText));
    if (ALevel >= 3) or (CStrLen(AText) > 0) and (AText[CStrLen(AText) - 1] = #10) then
      Flush(GLog);
  finally
    LeaveCriticalSection(GLock);
  end;
end;

procedure LlamaSetup(ACfg: TMemConfig);
var
  LPath: string;
begin
  GNoRepack := (ACfg.TrainBase = 'model') and (ACfg.TrainGpu < 0);
  GKvQ8 := ACfg.LlamaKvCache = 'q8_0';
  EnterCriticalSection(GLock);
  try
    LlamaLoad(ACfg.LlamaLibDir);
    { FPC unmasks floating-point exceptions per thread; ggml needs the C default }
    LlamaMaskFpu;
    if GLogOpen then
      Exit;
    LPath := IncludeTrailingPathDelimiter(ACfg.LogDir) + 'llama.log';
    AssignFile(GLog, LPath);
    if FileExists(LPath) then
      Append(GLog)
    else
      Rewrite(GLog);
    SetTextCodePage(GLog, CP_UTF8);
    GLogOpen := True;
    { MEMAGENT_DEBUG=1 leaves llama.cpp's own (unbuffered) stderr logging on }
    if GetEnvironmentVariable('MEMAGENT_DEBUG') <> '1' then
      llama_log_set(@LogCallback, nil);
    LlamaTrace('backend init');
    llama_backend_init;
  finally
    LeaveCriticalSection(GLock);
  end;
end;

type
  TLoadedModel = record
    Key: string;
    Model: PLlamaModel;
    Users: Integer;
  end;

var
  GModels: array of TLoadedModel;

function LlamaLoadModel(const APath: string; AGpu, AGpuLayers: Integer): PLlamaModel;
var
  MP: TLlamaModelParams;
  LKey: string;
  I: Integer;
begin
  (* One copy per file and device. The trainer asks for the model the chat engine
     already has when [consolidate] train_base = model and both roles share a device,
     and gets that copy: a consumer GPU holds the weights once, not once per role.
     llama.cpp keeps the weights read-only and the state in each context, so a
     training context and a chat context can share them; training waits while a
     turn is answered (TrainingHeld). *)
  LKey := ExpandFileName(APath) + '|' + IntToStr(AGpu) + '|' + IntToStr(AGpuLayers);
  EnterCriticalSection(GLock);
  try
    for I := 0 to High(GModels) do
      if GModels[I].Key = LKey then
      begin
        Inc(GModels[I].Users);
        LlamaTrace('sharing the loaded model ' + APath);
        Exit(GModels[I].Model);
      end;
  finally
    LeaveCriticalSection(GLock);
  end;
  MP := llama_model_default_params();
  if GNoRepack then
    MP.use_extra_bufts := False;
  (* one device per role: pinned to main_gpu instead of being split across all
     of them, so inference and training each keep their own GPU *)
  if AGpu < 0 then
    MP.n_gpu_layers := 0
  else
  begin
    MP.n_gpu_layers := AGpuLayers;
    MP.split_mode := LLAMA_SPLIT_MODE_NONE;
    MP.main_gpu := AGpu;
  end;
  LlamaTrace('loading model ' + APath);
  Result := llama_model_load_from_file(PAnsiChar(ToUtf8(APath)), MP);
  if Result = nil then
    raise ELlama.CreateFmt('llama.cpp could not load %s (see llama.log)', [APath]);
  EnterCriticalSection(GLock);
  try
    SetLength(GModels, Length(GModels) + 1);
    GModels[High(GModels)].Key := LKey;
    GModels[High(GModels)].Model := Result;
    GModels[High(GModels)].Users := 1;
  finally
    LeaveCriticalSection(GLock);
  end;
end;

procedure LlamaFreeModel(AModel: PLlamaModel);
var
  I: Integer;
  LLast: Boolean;
begin
  if AModel = nil then
    Exit;
  LLast := True;
  EnterCriticalSection(GLock);
  try
    for I := 0 to High(GModels) do
      if GModels[I].Model = AModel then
      begin
        Dec(GModels[I].Users);
        LLast := GModels[I].Users <= 0;
        if LLast then
        begin
          GModels[I] := GModels[High(GModels)];
          SetLength(GModels, Length(GModels) - 1);
        end;
        Break;
      end;
  finally
    LeaveCriticalSection(GLock);
  end;
  if LLast then
    llama_model_free(AModel);
end;

function LlamaModelUsers(AModel: PLlamaModel): Integer;
var
  I: Integer;
begin
  Result := 0;
  EnterCriticalSection(GLock);
  try
    for I := 0 to High(GModels) do
      if GModels[I].Model = AModel then
        Exit(GModels[I].Users);
  finally
    LeaveCriticalSection(GLock);
  end;
end;

(* the CPUs this process may use. FPC 3.2.2's TThread.ProcessorCount returned 1 on a
   4-core Linux machine, so "all cores but one" meant one thread for chat, training and
   the judge; Linux counts its processors in /proc/cpuinfo *)
function CpuCount: Integer;
var
  L: TStringList;
  I: Integer;
begin
  Result := 0;
  {$IFDEF LINUX}
  if FileExists('/proc/cpuinfo') then
  begin
    L := TStringList.Create;
    try
      try
        LoadLines(L, '/proc/cpuinfo');
        for I := 0 to L.Count - 1 do
          if Copy(L[I], 1, 9) = 'processor' then
            Inc(Result);
      except
        Result := 0;
      end;
    finally
      L.Free;
    end;
  end;
  {$ENDIF}
  if Result <= 0 then
    Result := TThread.ProcessorCount;
  if Result <= 0 then
    Result := 1;
end;

function LlamaThreads(AThreads: Integer): Integer;
begin
  (* All cores but one: ggml's workers spin while they wait, and with every
     core taken they fight the agent thread and ONNX Runtime. Measured on 4
     cores (tiny, 5 turns): 4 threads 1506 ms/turn, 3 threads 625 ms. *)
  Result := AThreads;
  if Result <= 0 then
    Result := Max(1, CpuCount - 1);
end;

function ChatMessages(const APairs: array of string): TJSONArray;
var
  I: Integer;
begin
  Result := TJSONArray.Create;
  I := 0;
  while I < High(APairs) do
  begin
    Result.Add(TJSONObject.Create(['role', APairs[I], 'content', APairs[I + 1]]));
    Inc(I, 2);
  end;
end;

constructor TLlamaChat.Create(AModel: PLlamaModel; ANCtx, AThreads: Integer);
var
  CP: TLlamaContextParams;
  P: PAnsiChar;
begin
  inherited Create;
  FModel := AModel;
  FScale := 1.0;
  FVocab := llama_model_get_vocab(FModel);
  P := llama_model_chat_template(FModel, nil);
  if P = nil then
    raise ELlama.Create('the GGUF model has no chat template');
  FTemplate := FromUtf8(P);
  if Pos('<|turn>', FTemplate) > 0 then
    FFormat := 'gemma4'
  else
    FFormat := '';
  if (Pos('<|im_start|>', FTemplate) > 0) and (Pos('<think>', FTemplate) > 0) then
    FReasoning := 'think'
  else if (Pos('<|start|>', FTemplate) > 0) and (Pos('<|channel|>', FTemplate) > 0) then
    FReasoning := 'harmony'
  else
    FReasoning := '';
  CP := llama_context_default_params();
  CP.n_ctx := ANCtx;
  CP.n_batch := ANCtx;   { a whole prompt decodes in one call }
  CP.n_threads := AThreads;
  CP.n_threads_batch := AThreads;
  CP.no_perf := True;
  if GKvQ8 then
  begin
    CP.type_k := GGML_TYPE_Q8_0;
    CP.type_v := GGML_TYPE_Q8_0;
    CP.flash_attn_type := LLAMA_FLASH_ATTN_ENABLED;
  end;
  LlamaTrace('creating context');
  FCtx := llama_init_from_model(FModel, CP);
  if FCtx = nil then
    raise ELlama.Create('llama.cpp could not create a context');
end;

destructor TLlamaChat.Destroy;
begin
  if FCtx <> nil then
    llama_free(FCtx);
  inherited Destroy;
end;

function TLlamaChat.RenderGemma4(AMessages: TJSONArray; AAddAssistant: Boolean): string;
var
  I: Integer;
  LRole: string;
begin
  (* Gemma 4's canonical template, the plain-text path: <bos>, then each message as
     <|turn>role\n content <turn|>\n (assistant is "model"), and <|turn>model\n to
     open the reply. Thinking stays off: it needs <|think|> in the system prompt.
     The tokenizer adds no special tokens here (Tokenize), so <bos> is written out. *)
  Result := '<bos>';
  for I := 0 to AMessages.Count - 1 do
  begin
    LRole := AMessages.Objects[I].Get('role', 'user');
    if LRole = 'assistant' then
      LRole := 'model';
    Result := Result + '<|turn>' + LRole + #10 + AMessages.Objects[I].Get('content', '') + '<turn|>' + #10;
  end;
  if AAddAssistant then
    Result := Result + '<|turn>model' + #10;
end;

function TLlamaChat.Prompt(AMessages: TJSONArray; AAddAssistant: Boolean): string;
var
  LMsgs: array of TLlamaChatMessage;
  LStrs: array of UTF8String;
  LTmpl, LBuf: UTF8String;
  I, N: Integer;
begin
  if FFormat = 'gemma4' then
    Exit(RenderGemma4(AMessages, AAddAssistant));
  SetLength(LMsgs, AMessages.Count);
  SetLength(LStrs, AMessages.Count * 2);
  for I := 0 to AMessages.Count - 1 do
  begin
    { held in LStrs until the call returns: the records only point at them }
    LStrs[2 * I] := ToUtf8(AMessages.Objects[I].Get('role', 'user'));
    LStrs[2 * I + 1] := ToUtf8(AMessages.Objects[I].Get('content', ''));
    LMsgs[I].role := PAnsiChar(LStrs[2 * I]);
    LMsgs[I].content := PAnsiChar(LStrs[2 * I + 1]);
  end;
  LTmpl := ToUtf8(FTemplate);
  SetLength(LBuf, 4096);
  N := llama_chat_apply_template(PAnsiChar(LTmpl), @LMsgs[0], Length(LMsgs), AAddAssistant,
    PAnsiChar(LBuf), Length(LBuf));
  if N > Length(LBuf) then
  begin
    SetLength(LBuf, N);
    N := llama_chat_apply_template(PAnsiChar(LTmpl), @LMsgs[0], Length(LMsgs), AAddAssistant,
      PAnsiChar(LBuf), Length(LBuf));
  end;
  if N < 0 then
    raise ELlama.Create('llama.cpp does not know this model''s chat template');
  Result := FromUtf8(PAnsiChar(LBuf), N);
  (* reasoning off: each assistant turn, past (a training example) or opened
     here, starts on the answer, so a prompt stays a prefix of its example *)
  if FReasoning = 'think' then
  begin
    Result := StringReplace(Result, '<|im_start|>assistant' + #10, '<|im_start|>assistant' + #10 +
      '<think>' + #10#10 + '</think>' + #10#10, [rfReplaceAll]);
  end
  else if FReasoning = 'harmony' then
  begin
    Result := StringReplace(Result, '<|start|>assistant<|message|>', '<|start|>assistant<|channel|>final<|message|>',
      [rfReplaceAll]);
    if AAddAssistant then
      Result := Result + '<|channel|>final<|message|>';
  end;
end;

function StripThinking(const AText: string): string;
var
  P: Integer;
begin
  Result := AText;
  if Copy(TrimLeft(Result), 1, 7) <> '<think>' then
    Exit;
  P := Pos('</think>', Result);
  if P > 0 then
    Result := TrimLeft(Copy(Result, P + 8, MaxInt))
  else
    Result := '';   { cut off while thinking: no answer }
end;

function TLlamaChat.Tokenize(const AText: string): TLlamaTokens;
var
  N: Integer;
  LText: UTF8String;
begin
  (* the template already holds the special tokens, as in memlib.generate
     (add_special_tokens=False); parse_special turns them into token ids *)
  LText := ToUtf8(AText);
  Result := nil;
  SetLength(Result, Length(LText) + 16);
  N := llama_tokenize(FVocab, PAnsiChar(LText), Length(LText), @Result[0], Length(Result), False, True);
  if N < 0 then
  begin
    SetLength(Result, -N);
    N := llama_tokenize(FVocab, PAnsiChar(LText), Length(LText), @Result[0], Length(Result), False, True);
  end;
  if N < 0 then
    raise ELlama.Create('tokenize failed');
  SetLength(Result, N);
end;

function TLlamaChat.Piece(AToken: TLlamaToken): UTF8String;
var
  N: Integer;
begin
  Result := '';
  SetLength(Result, 64);
  N := llama_token_to_piece(FVocab, AToken, PAnsiChar(Result), Length(Result), 0, False);
  if N < 0 then
  begin
    SetLength(Result, -N);
    N := llama_token_to_piece(FVocab, AToken, PAnsiChar(Result), Length(Result), 0, False);
  end;
  SetLength(Result, Max(N, 0));
end;

function TLlamaChat.NewSampler(ATemperature: Double; ANCtx: Integer): PLlamaSampler;
begin
  Result := llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(Result, llama_sampler_init_penalties(llama_vocab_n_tokens(FVocab), ANCtx, 1.1, 0, 0));
  if ATemperature > 0 then
  begin
    llama_sampler_chain_add(Result, llama_sampler_init_temp(ATemperature));
    llama_sampler_chain_add(Result, llama_sampler_init_top_p(0.9, 1));
    llama_sampler_chain_add(Result, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
  end
  else
    llama_sampler_chain_add(Result, llama_sampler_init_greedy());
end;

{ the length of the longest prefix of S that ends on a whole UTF-8 character }
function Utf8Whole(const S: UTF8String): Integer;
var
  I, LNeed: Integer;
  B: Byte;
begin
  Result := Length(S);
  I := Length(S);
  { walk back over continuation bytes to the lead byte of the last character }
  while (I > 0) and ((Byte(S[I]) and $C0) = $80) and (Length(S) - I < 3) do
    Dec(I);
  if I = 0 then
    Exit;
  B := Byte(S[I]);
  if B < $80 then
    LNeed := 1
  else if (B and $E0) = $C0 then
    LNeed := 2
  else if (B and $F0) = $E0 then
    LNeed := 3
  else if (B and $F8) = $F0 then
    LNeed := 4
  else
    LNeed := 1;
  if Length(S) - I + 1 < LNeed then
    Result := I - 1;
end;

function TLlamaChat.Generate(AMessages: TJSONArray; AAdapter: PLlamaAdapter; AMaxNewTokens: Integer;
  ATemperature: Double; AOnToken: TTextEvent): string;
var
  LAdapters: TLlamaAdapters;
begin
  LAdapters := nil;
  if AAdapter <> nil then
  begin
    SetLength(LAdapters, 1);
    LAdapters[0] := AAdapter;
  end;
  Result := GenerateWith(AMessages, LAdapters, AMaxNewTokens, ATemperature, AOnToken);
end;

(* streams the part of AText after AShown that is not a leading <think> block;
   AFinal: the text is complete (an unclosed block is never shown) *)
procedure ShowNew(AOnToken: TTextEvent; const AText: string; var AShown: Integer; AFinal: Boolean);
var
  LLead: string;
  P: Integer;
begin
  LLead := TrimLeft(AText);
  if AShown = 0 then
  begin
    { not yet sure: the text could still become "<think>" }
    if (Length(LLead) < 7) and (Copy('<think>', 1, Length(LLead)) = LLead) and not AFinal then
      Exit;
    if Copy(LLead, 1, 7) = '<think>' then
    begin
      P := Pos('</think>', AText);
      if P = 0 then
        Exit;
      AShown := P + 7;
      while (AShown < Length(AText)) and (CharIn(AText[AShown + 1], [#9, #10, #13, ' '])) do
        Inc(AShown);
    end;
  end;
  if Length(AText) > AShown then
  begin
    AOnToken(Copy(AText, AShown + 1, MaxInt));
    AShown := Length(AText);
  end;
end;

function TLlamaChat.GenerateWith(AMessages: TJSONArray; const AAdapters: TLlamaAdapters; AMaxNewTokens: Integer;
  ATemperature: Double; AOnToken: TTextEvent): string;
var
  LScales: array of Single;
  LToks: TLlamaTokens;
  LTok: TLlamaToken;
  NPrompt, NCtx, NBatch, I, LDone, LChunk, LWhole: Integer;
  LSmpl: PLlamaSampler;
  LPending: UTF8String;
  LShown: Integer;
begin
  LToks := Tokenize(Prompt(AMessages));
  NPrompt := Length(LToks);
  NCtx := llama_n_ctx(FCtx);
  if NPrompt >= NCtx then
    raise ELlama.CreateFmt('prompt is %d tokens, the context holds %d (ctx_tokens in models.json)',
      [NPrompt, NCtx]);
  if NPrompt + AMaxNewTokens > NCtx then
    AMaxNewTokens := NCtx - NPrompt;

  llama_memory_clear(llama_get_memory(FCtx), True);
  if Length(AAdapters) > 0 then
  begin
    SetLength(LScales, Length(AAdapters));
    for I := 0 to High(LScales) do
      LScales[I] := FScale;
    llama_set_adapters_lora(FCtx, @AAdapters[0], Length(AAdapters), @LScales[0]);
  end
  else
    llama_set_adapters_lora(FCtx, nil, 0, nil);
  LSmpl := NewSampler(ATemperature, NCtx);
  try
    { prompt tokens count for the repetition penalty, as in transformers }
    for I := 0 to NPrompt - 1 do
      llama_sampler_accept(LSmpl, LToks[I]);
    NBatch := llama_n_batch(FCtx);
    LDone := 0;
    while LDone < NPrompt do
    begin
      LChunk := Min(NBatch, NPrompt - LDone);
      if llama_decode(FCtx, llama_batch_get_one(@LToks[LDone], LChunk)) <> 0 then
        raise ELlama.Create('llama_decode failed on the prompt');
      Inc(LDone, LChunk);
    end;

    Result := '';
    LPending := '';
    LShown := 0;
    for I := 1 to AMaxNewTokens do
    begin
      LTok := llama_sampler_sample(LSmpl, FCtx, -1);
      if llama_vocab_is_eog(FVocab, LTok) then
        Break;
      LPending := LPending + Piece(LTok);
      { a token can end inside a multi-byte character: hold the tail back }
      LWhole := Utf8Whole(LPending);
      if LWhole > 0 then
      begin
        Result := Result + FromUtf8(PAnsiChar(LPending), LWhole);
        LPending := Copy(LPending, LWhole + 1, MaxInt);
        { stream what is not thinking: a leading <think> block is held until it closes }
        if Assigned(AOnToken) then
          ShowNew(AOnToken, Result, LShown, False);
      end;
      if llama_decode(FCtx, llama_batch_get_one(@LTok, 1)) <> 0 then
        raise ELlama.Create('llama_decode failed');
    end;
    (* a reply cut off by max_new_tokens can end inside a character (half an
       emoji): what is left over is not text, so it is dropped *)
    Result := Result + FromUtf8(PAnsiChar(LPending), Utf8Whole(LPending));
    if Assigned(AOnToken) then
      ShowNew(AOnToken, Result, LShown, True);
  finally
    llama_sampler_free(LSmpl);
  end;
  Result := Trim(StripThinking(Result));
end;

initialization
  InitCriticalSection(GLock);

finalization
  if GLogOpen then
    CloseFile(GLog);
  DoneCriticalSection(GLock);
end.
