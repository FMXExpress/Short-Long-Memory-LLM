unit Mem.Main;

(* The memagent program: configuration, provisioning, the models, the agent and the
   read-eval loop. memagent.lpr (Free Pascal) and memagent.dpr (Delphi) only call Run. *)

{$I memagent.inc}

interface

procedure Run;

implementation

uses
  {$IF DEFINED(FPC) AND DEFINED(UNIX)}termio,{$IFEND}
  {$IF NOT DEFINED(FPC) AND DEFINED(POSIX)}Posix.Unistd,{$IFEND}
  SysUtils, Classes, StrUtils,
  Mem.Config, Mem.Db, Mem.Store, Mem.Engine, Mem.Setup, Mem.Consolidate, Mem.Retrieval, Mem.Agent, Mem.Body,
  Mem.Decide, Mem.Layout;

{ stdin is a terminal (prompts are shown) rather than a pipe (each line is echoed) }
function StdinIsTerminal: Boolean;
begin
  {$IF DEFINED(FPC) AND DEFINED(UNIX)}
  Result := IsATTY(0) = 1;
  {$ELSEIF NOT DEFINED(FPC) AND DEFINED(POSIX)}
  Result := isatty(0) = 1;
  {$ELSE}
  Result := True;
  {$IFEND}
end;

procedure Run;
var
  Cfg: TMemConfig;
  Store: TMemStore;
  Engine: TEngine;
  Cons: TConsolidator;
  Ret, Guard: TRetrieval;
  Agent: TAgent;
  Body: TBody;
  Judge: TJudge;
  JudgePath: string;
  Line: string;
  Interactive: Boolean;
begin
  Interactive := StdinIsTerminal;
  Cfg := TMemConfig.Create;
  try
    try
      Cfg.Load;
    except
      on E: Exception do
      begin
        WriteLn(ErrOutput, 'memagent: configuration error: ', E.Message);
        ExitCode := 2;
        Exit;
      end;
    end;
    if Cfg.Provision then
    begin
      (* everything a first run would fetch: the GGUF model for the llama
         engine, ONNX Runtime + embedder + reranker + guard model *)
      if ((Cfg.Engine = 'python') or EnsureGguf(Cfg, True)) and EnsureRetrieval(Cfg, True) then
        WriteLn('models ready in ', Cfg.CacheDir)
      else
        ExitCode := 1;
      Exit;
    end;
    if Cfg.AutoProvision and (Cfg.Embedder = 'auto') then
      EnsureRetrieval(Cfg, False);
    (* the model first, so the layout knows its size: whether an f32 training copy fits
       beside it in RAM or on the card (Mem.Layout) *)
    if Cfg.AutoProvision and (Cfg.Engine <> 'python') then
      EnsureGguf(Cfg, False);
    WriteLn('memagent - profile ', Cfg.ProfileName, ' (', Cfg.BaseModel, ')');
    try
      WriteLn(ResolveLayout(Cfg));
    except
      on E: ELayout do
      begin
        WriteLn(ErrOutput, 'memagent: ', E.Message);
        ExitCode := 2;
        Exit;
      end;
    end;
    if Cfg.ProfileTrainer = 'none' then
      WriteLn('loading model on ', DeviceName(Cfg.InferGpu), ' (chat only)...')
    else
      WriteLn('loading model on ', DeviceName(Cfg.InferGpu), ', training on ', DeviceName(Cfg.TrainGpu), '...');
    Ret := TRetrieval.Create(Cfg.CacheDir, Cfg.Embedder, Cfg.EmbedModel, Cfg.Reranker, Cfg.RerankModel);
    WriteLn('recall: ', Ret.Describe);
    Guard := nil;
    if Cfg.Guard <> 'off' then
    begin
      Guard := TRetrieval.Create(Cfg.CacheDir, 'off', '', 'auto', Cfg.GuardModel);
      if not Guard.HasReranker then
      begin
        if Cfg.Guard = 'on' then
          WriteLn(ErrOutput, 'guard: ', Cfg.GuardModel, ' is not provisioned (memagent --provision); guard off');
        FreeAndNil(Guard);
      end;
    end;
    WriteLn('guard: ', IfThen(Guard = nil, 'off', 'on (' + Cfg.GuardModel + ')'));
    Store := TMemStore.Create(Cfg.DbPath);
    { [agent] engine: the model behind the one TEngine seam }
    Engine := CreateEngine(Cfg);
    ResolveTrainer(Cfg);
    Cons := TConsolidator.Create(Cfg);
    Agent := TAgent.Create(Cfg, Store, Engine, Cons, Ret, Guard);
    { [judge]: a decision model for the answer guard and merges; any failure leaves the rules }
    Judge := nil;
    if not SameText(Cfg.JudgeModel, 'off') and (Cfg.JudgeModel <> '') then
      try
        JudgePath := JudgeModelPath(Cfg, True);
        if JudgePath = '' then
          WriteLn('judge: off (no model at ', Cfg.JudgeModel, ')')
        else
        begin
          Judge := TJudge.Create(Cfg, JudgePath);
          WriteLn('judge: ', Judge.Describe, IfThen(Cfg.JudgeGuard, '; decides the guard', ''),
            IfThen(Cfg.JudgeMerge, '; vetoes unsure merges', ''));
        end;
      except
        on E: Exception do
        begin
          WriteLn('judge: off (', E.Message, ')');
          FreeAndNil(Judge);
        end;
      end;
    Agent.Judge := Judge;
    { [body]: optional; a body that does not start leaves memagent talking, not acting }
    Body := nil;
    try
      Body := CreateBody(Cfg);
      if Body <> nil then
        WriteLn('body: ', Body.Describe, IfThen(Cfg.BodyConfirm, '; /do <task> asks before it acts', ''));
    except
      on E: Exception do
        WriteLn('body: off (', E.Message, ')');
    end;
    Agent.Body := Body;
    try
      WriteLn('ready: ', Engine.Describe, '. /help for commands.');
      Agent.Startup;
      while True do
      begin
        if Interactive then
          Write('you> ');
        Flush(Output);
        if EOF(Input) then
          Break;
        ReadLn(Line);
        Line := Trim(Line);
        if Line = '' then
        begin
          Agent.PollConsolidation;
          Continue;
        end;
        if not Interactive then
          WriteLn('you> ', Line);
        Agent.BeginLine(Line);
        try
          try
            if Line[1] = '/' then
            begin
              if not Agent.Command(Line) then
                Break;
            end
            else
              Agent.Turn(Line);
          except
            on E: Exception do
              WriteLn('[error] ', E.ClassName, ': ', E.Message);
          end;
        finally
          Agent.EndLine;
        end;
      end;
      { an idle-time run waiting for idle time would hold up quitting }
      TrainNow(True);
      { a fast run is redone from the same facts next time; a deep sleep is worth finishing }
      if Cons.Running and (Cons.Tier = 'fast') then
      begin
        Cons.Cancel;
        Cons.WaitFor;
        Agent.PollConsolidation;
      end;
      if Cons.Running then
      begin
        WriteLn('[sleep] waiting for the running consolidation to finish...');
        Cons.WaitFor;
        Agent.PollConsolidation;
      end;
    finally
      Agent.Free;
      Body.Free;
      Judge.Free;
      Cons.Free;
      Engine.Free;
      Store.Free;
      Ret.Free;
      Guard.Free;
    end;
  finally
    Cfg.Free;
  end;
end;

end.
