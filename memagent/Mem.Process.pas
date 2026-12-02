unit Mem.Process;

(* Child processes with pipes, under Free Pascal and Delphi.

   Free Pascal: TProcess is the Process unit's own class, unchanged.

   Delphi: TProcess is the part of that API memagent uses: Executable, Parameters,
   Environment (empty: the parent's; otherwise exactly these NAME=value lines, as in
   FPC), Options [poUsePipes, poStderrToOutPut], Execute, Running, WaitOnExit,
   Terminate, CloseInput, ExitStatus/ExitCode, and the pipes as Input (the child's
   stdin) and Output (its stdout, with NumBytesAvailable). Without poStderrToOutPut
   the child's stderr goes to the null device: memagent never reads it (FPC leaves
   it in a pipe nobody reads). Windows uses CreateProcess; Linux and macOS fork and
   exec.

   Bytes cross the pipes unchanged; Mem.Text turns them into text. *)

{$I memagent.inc}

interface

{$IFDEF FPC}

uses
  Process;

type
  TProcess = Process.TProcess;
  TProcessOptions = Process.TProcessOptions;

const
  poUsePipes = Process.poUsePipes;
  poStderrToOutPut = Process.poStderrToOutPut;

{$ELSE}

uses
  System.SysUtils, System.Classes
  {$IFDEF MSWINDOWS}, Winapi.Windows{$ENDIF};

type
  TProcessOption = (poUsePipes, poStderrToOutPut);
  TProcessOptions = set of TProcessOption;

  { one end of a pipe }
  TPipeStream = class(TStream)
  private
    FHandle: THandle;
  public
    constructor Create(AHandle: THandle);
    destructor Destroy; override;
    function Read(var ABuffer; ACount: Longint): Longint; override;
    function Write(const ABuffer; ACount: Longint): Longint; override;
    function Seek(const AOffset: Int64; AOrigin: TSeekOrigin): Int64; override;
    { bytes that can be read now without blocking }
    function NumBytesAvailable: Cardinal;
    procedure CloseHandle;
  end;

  TProcess = class
  private
    FExecutable: string;
    FParameters, FEnvironment: TStringList;
    FOptions: TProcessOptions;
    FInput, FOutput: TPipeStream;
    FExitCode: Integer;
    FDone: Boolean;
    {$IFDEF MSWINDOWS}
    FProcess: THandle;
    {$ELSE}
    FPid: Integer;
    {$ENDIF}
    function GetParameters: TStrings;
    function GetEnvironment: TStrings;
    procedure Reap(AWait: Boolean);
  public
    constructor Create(AOwner: TComponent);
    destructor Destroy; override;
    procedure Execute;
    function Running: Boolean;
    procedure WaitOnExit; overload;
    { False when the process is still running after ATimeoutMs }
    function WaitOnExit(ATimeoutMs: Integer): Boolean; overload;
    function Terminate(AExitCode: Integer): Boolean;
    procedure CloseInput;
    function ExitStatus: Integer;
    function ExitCode: Integer;
    property Executable: string read FExecutable write FExecutable;
    property Parameters: TStrings read GetParameters;
    property Environment: TStrings read GetEnvironment;
    property Options: TProcessOptions read FOptions write FOptions;
    property Input: TPipeStream read FInput;
    property Output: TPipeStream read FOutput;
  end;

{ runs AExe with AArgs, waits, and returns its exit code (FPC's SysUtils.ExecuteProcess) }
function ExecuteProcess(const AExe: string; const AArgs: array of string): Integer;

{$ENDIF}

implementation

{$IFNDEF FPC}

{$IFDEF POSIX}
uses
  Posix.Base, Posix.Unistd, Posix.SysWait, Posix.Signal, Posix.Fcntl, Posix.Errno, Posix.Stdlib, Posix.Time;

var
  environ: PPAnsiChar; external libc name 'environ';
{$ENDIF}

{ TPipeStream }

constructor TPipeStream.Create(AHandle: THandle);
begin
  inherited Create;
  FHandle := AHandle;
end;

destructor TPipeStream.Destroy;
begin
  CloseHandle;
  inherited Destroy;
end;

procedure TPipeStream.CloseHandle;
begin
  if FHandle = THandle(-1) then
    Exit;
  {$IFDEF MSWINDOWS}
  Winapi.Windows.CloseHandle(FHandle);
  {$ELSE}
  __close(FHandle);
  {$ENDIF}
  FHandle := THandle(-1);
end;

function TPipeStream.Read(var ABuffer; ACount: Longint): Longint;
{$IFDEF MSWINDOWS}
var
  N: DWORD;
{$ENDIF}
begin
  if (FHandle = THandle(-1)) or (ACount <= 0) then
    Exit(0);
  {$IFDEF MSWINDOWS}
  { a closed write end (the child exited) reads as the end of the stream }
  if not ReadFile(FHandle, ABuffer, ACount, N, nil) then
    Exit(0);
  Result := N;
  {$ELSE}
  repeat
    Result := __read(FHandle, @ABuffer, ACount);
  until (Result >= 0) or (errno <> EINTR);
  if Result < 0 then
    Result := 0;
  {$ENDIF}
end;

function TPipeStream.Write(const ABuffer; ACount: Longint): Longint;
{$IFDEF MSWINDOWS}
var
  N: DWORD;
{$ENDIF}
begin
  if (FHandle = THandle(-1)) or (ACount <= 0) then
    Exit(0);
  {$IFDEF MSWINDOWS}
  if not WriteFile(FHandle, ABuffer, ACount, N, nil) then
    Exit(0);
  Result := N;
  {$ELSE}
  repeat
    Result := __write(FHandle, @ABuffer, ACount);
  until (Result >= 0) or (errno <> EINTR);
  if Result < 0 then
    Result := 0;
  {$ENDIF}
end;

function TPipeStream.Seek(const AOffset: Int64; AOrigin: TSeekOrigin): Int64;
begin
  Result := 0;   { a pipe has no position }
end;

function TPipeStream.NumBytesAvailable: Cardinal;
{$IFDEF MSWINDOWS}
var
  LAvail: DWORD;
{$ELSE}
const
  FIONREAD = {$IFDEF MACOS}$4004667F{$ELSE}$541B{$ENDIF};
var
  LAvail: Integer;
{$ENDIF}
begin
  Result := 0;
  if FHandle = THandle(-1) then
    Exit;
  {$IFDEF MSWINDOWS}
  if PeekNamedPipe(FHandle, nil, 0, nil, @LAvail, nil) then
    Result := LAvail;
  {$ELSE}
  LAvail := 0;
  if ioctl(FHandle, FIONREAD, @LAvail) = 0 then
    Result := Cardinal(LAvail);
  {$ENDIF}
end;

{ TProcess }

constructor TProcess.Create(AOwner: TComponent);
begin
  inherited Create;
  FParameters := TStringList.Create;
  FEnvironment := TStringList.Create;
  {$IFDEF MSWINDOWS}
  FProcess := 0;
  {$ELSE}
  FPid := 0;
  {$ENDIF}
end;

destructor TProcess.Destroy;
begin
  FInput.Free;
  FOutput.Free;
  {$IFDEF MSWINDOWS}
  if FProcess <> 0 then
    Winapi.Windows.CloseHandle(FProcess);
  {$ELSE}
  if (FPid > 0) and not FDone then
    Reap(False);
  {$ENDIF}
  FParameters.Free;
  FEnvironment.Free;
  inherited Destroy;
end;

function TProcess.GetParameters: TStrings;
begin
  Result := FParameters;
end;

function TProcess.GetEnvironment: TStrings;
begin
  Result := FEnvironment;
end;

procedure TProcess.CloseInput;
begin
  if FInput <> nil then
    FInput.CloseHandle;
end;

function TProcess.ExitStatus: Integer;
begin
  Result := FExitCode;
end;

function TProcess.ExitCode: Integer;
begin
  Result := FExitCode;
end;

{$IFDEF MSWINDOWS}

{ one argument, quoted the way the C runtime's argv parser reads it back }
function QuoteArg(const S: string): string;
var
  I, LSlashes: Integer;
begin
  if (S <> '') and (LastDelimiter(' '#9'"', S) = 0) then
    Exit(S);
  { backslashes are literal unless they come before a quote; then each doubles }
  Result := '"';
  LSlashes := 0;
  for I := 1 to Length(S) do
    if S[I] = '\' then
      Inc(LSlashes)
    else if S[I] = '"' then
    begin
      Result := Result + StringOfChar('\', 2 * LSlashes + 1) + '"';
      LSlashes := 0;
    end
    else
    begin
      Result := Result + StringOfChar('\', LSlashes) + S[I];
      LSlashes := 0;
    end;
  Result := Result + StringOfChar('\', 2 * LSlashes) + '"';
end;

procedure TProcess.Execute;
var
  SA: TSecurityAttributes;
  SI: TStartupInfo;
  PI: TProcessInformation;
  LInRead, LInWrite, LOutRead, LOutWrite, LNul: THandle;
  LCmd, LEnvBlock: string;
  LEnv: Pointer;
  LFlags: DWORD;
  I: Integer;
begin
  FillChar(SA, SizeOf(SA), 0);
  SA.nLength := SizeOf(SA);
  SA.bInheritHandle := True;
  LInRead := 0; LInWrite := 0; LOutRead := 0; LOutWrite := 0; LNul := 0;
  if poUsePipes in FOptions then
  begin
    if not CreatePipe(LInRead, LInWrite, @SA, 0) or not CreatePipe(LOutRead, LOutWrite, @SA, 0) then
      RaiseLastOSError;
    { the parent's ends stay out of the child }
    SetHandleInformation(LInWrite, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(LOutRead, HANDLE_FLAG_INHERIT, 0);
  end;
  FillChar(SI, SizeOf(SI), 0);
  SI.cb := SizeOf(SI);
  if poUsePipes in FOptions then
  begin
    SI.dwFlags := STARTF_USESTDHANDLES;
    SI.hStdInput := LInRead;
    SI.hStdOutput := LOutWrite;
    if poStderrToOutPut in FOptions then
      SI.hStdError := LOutWrite
    else
    begin
      LNul := CreateFile('NUL', GENERIC_WRITE, FILE_SHARE_READ or FILE_SHARE_WRITE, @SA, OPEN_EXISTING, 0, 0);
      SI.hStdError := LNul;
    end;
  end;
  LCmd := QuoteArg(FExecutable);
  for I := 0 to FParameters.Count - 1 do
    LCmd := LCmd + ' ' + QuoteArg(FParameters[I]);
  UniqueString(LCmd);   { CreateProcessW may write to the command line }
  LEnv := nil;
  LFlags := CREATE_NO_WINDOW or CREATE_UNICODE_ENVIRONMENT;
  if FEnvironment.Count > 0 then
  begin
    LEnvBlock := '';
    for I := 0 to FEnvironment.Count - 1 do
      LEnvBlock := LEnvBlock + FEnvironment[I] + #0;
    LEnvBlock := LEnvBlock + #0;
    LEnv := PChar(LEnvBlock);
  end;
  try
    if not CreateProcess(nil, PChar(LCmd), nil, nil, True, LFlags, LEnv, nil, SI, PI) then
      raise EOSError.CreateFmt('cannot run %s: %s', [FExecutable, SysErrorMessage(GetLastError)]);
  finally
    { the child's ends now belong to the child }
    if LInRead <> 0 then
      Winapi.Windows.CloseHandle(LInRead);
    if LOutWrite <> 0 then
      Winapi.Windows.CloseHandle(LOutWrite);
    if LNul <> 0 then
      Winapi.Windows.CloseHandle(LNul);
  end;
  Winapi.Windows.CloseHandle(PI.hThread);
  FProcess := PI.hProcess;
  FDone := False;
  if poUsePipes in FOptions then
  begin
    FInput := TPipeStream.Create(LInWrite);
    FOutput := TPipeStream.Create(LOutRead);
  end;
end;

procedure TProcess.Reap(AWait: Boolean);
var
  LCode: DWORD;
begin
  if FDone or (FProcess = 0) then
    Exit;
  if AWait then
    WaitForSingleObject(FProcess, INFINITE);
  if GetExitCodeProcess(FProcess, LCode) and (LCode <> STILL_ACTIVE) then
  begin
    FExitCode := Integer(LCode);
    FDone := True;
  end;
end;

function TProcess.Running: Boolean;
begin
  Reap(False);
  Result := (FProcess <> 0) and not FDone;
end;

procedure TProcess.WaitOnExit;
begin
  Reap(True);
end;

function TProcess.WaitOnExit(ATimeoutMs: Integer): Boolean;
begin
  if (FProcess <> 0) and not FDone then
    WaitForSingleObject(FProcess, Cardinal(ATimeoutMs));
  Reap(False);
  Result := FDone;
end;

function TProcess.Terminate(AExitCode: Integer): Boolean;
begin
  Result := (FProcess <> 0) and not FDone and TerminateProcess(FProcess, Cardinal(AExitCode));
  if Result then
    WaitOnExit(5000);
end;

{$ELSE}

procedure TProcess.Execute;
var
  LIn, LOut: array[0..1] of Integer;
  LArgs: array of UTF8String;
  LArgv: array of PAnsiChar;
  LEnvs: array of UTF8String;
  LEnvp: array of PAnsiChar;
  LExe: UTF8String;
  LNul, I: Integer;
begin
  if poUsePipes in FOptions then
    if (pipe(@LIn[0]) <> 0) or (pipe(@LOut[0]) <> 0) then
      RaiseLastOSError;
  { everything the child needs is built before fork: allocating after it is unsafe }
  LExe := UTF8Encode(FExecutable);
  SetLength(LArgs, FParameters.Count + 1);
  LArgs[0] := LExe;
  for I := 0 to FParameters.Count - 1 do
    LArgs[I + 1] := UTF8Encode(FParameters[I]);
  SetLength(LArgv, Length(LArgs) + 1);
  for I := 0 to High(LArgs) do
    LArgv[I] := PAnsiChar(LArgs[I]);
  LArgv[High(LArgv)] := nil;
  SetLength(LEnvs, FEnvironment.Count);
  SetLength(LEnvp, FEnvironment.Count + 1);
  for I := 0 to FEnvironment.Count - 1 do
  begin
    LEnvs[I] := UTF8Encode(FEnvironment[I]);
    LEnvp[I] := PAnsiChar(LEnvs[I]);
  end;
  LEnvp[High(LEnvp)] := nil;
  LNul := -1;
  if (poUsePipes in FOptions) and not (poStderrToOutPut in FOptions) then
    LNul := __open('/dev/null', O_WRONLY);
  FPid := fork;
  if FPid < 0 then
    RaiseLastOSError;
  if FPid = 0 then
  begin
    { the child }
    if poUsePipes in FOptions then
    begin
      dup2(LIn[0], 0);
      dup2(LOut[1], 1);
      if poStderrToOutPut in FOptions then
        dup2(LOut[1], 2)
      else if LNul >= 0 then
        dup2(LNul, 2);
      __close(LIn[0]); __close(LIn[1]); __close(LOut[0]); __close(LOut[1]);
    end;
    if FEnvironment.Count > 0 then
      environ := @LEnvp[0];
    execvp(PAnsiChar(LExe), @LArgv[0]);
    _exit(127);
  end;
  if LNul >= 0 then
    __close(LNul);
  FDone := False;
  if poUsePipes in FOptions then
  begin
    __close(LIn[0]);
    __close(LOut[1]);
    FInput := TPipeStream.Create(THandle(LIn[1]));
    FOutput := TPipeStream.Create(THandle(LOut[0]));
  end;
end;

procedure TProcess.Reap(AWait: Boolean);
var
  LStatus, LFlags: Integer;
begin
  if FDone or (FPid <= 0) then
    Exit;
  if AWait then
    LFlags := 0
  else
    LFlags := WNOHANG;
  LStatus := 0;
  if waitpid(FPid, @LStatus, LFlags) = FPid then
  begin
    FDone := True;
    if WIFEXITED(LStatus) then
      FExitCode := WEXITSTATUS(LStatus)
    else
      FExitCode := 128 + WTERMSIG(LStatus);
  end;
end;

function TProcess.Running: Boolean;
begin
  Reap(False);
  Result := (FPid > 0) and not FDone;
end;

procedure TProcess.WaitOnExit;
begin
  Reap(True);
end;

function TProcess.WaitOnExit(ATimeoutMs: Integer): Boolean;
var
  LUntil: UInt64;
begin
  LUntil := TThread.GetTickCount64 + UInt64(ATimeoutMs);
  repeat
    Reap(False);
    if FDone or (FPid <= 0) then
      Break;
    Sleep(20);
  until TThread.GetTickCount64 >= LUntil;
  Result := FDone;
end;

function TProcess.Terminate(AExitCode: Integer): Boolean;
begin
  Result := (FPid > 0) and not FDone and (kill(FPid, SIGKILL) = 0);
  if Result then
    WaitOnExit(5000);
end;

{$ENDIF}

function ExecuteProcess(const AExe: string; const AArgs: array of string): Integer;
var
  P: TProcess;
  I: Integer;
begin
  P := TProcess.Create(nil);
  try
    P.Executable := AExe;
    for I := 0 to High(AArgs) do
      P.Parameters.Add(AArgs[I]);
    P.Execute;
    P.WaitOnExit;
    Result := P.ExitCode;
  finally
    P.Free;
  end;
end;

{$ENDIF}

end.
