unit Mem.Db;

(* Minimal SQLite wrapper over the C API, loaded at run time (the system's
   libsqlite3, or sqlite3.dll next to the executable). Statements run in
   autocommit mode, so the Python trainer can read facts at any moment
   without waiting on a transaction memagent forgot to close. Text crosses the
   C API as UTF-8 (Mem.Text), so it works the same under Free Pascal and Delphi. *)

{$I memagent.inc}

interface

uses
  SysUtils, Mem.DynLib, Mem.Text;

type
  ESqlite = class(Exception);
  psqlite3 = Pointer;
  psqlite3_stmt = Pointer;

  TSqlStmt = class
  private
    FDb: psqlite3;
    FStmt: psqlite3_stmt;
  public
    constructor Create(ADb: psqlite3; const ASql: string; const AArgs: array of const);
    destructor Destroy; override;
    function Step: Boolean;
    function Int(ACol: Integer): Int64;
    function Str(ACol: Integer): string;
    function Float(ACol: Integer): Double;
    function Blob(ACol: Integer): TBytes;
    procedure BindBlob(AIndex: Integer; const AData: TBytes);
  end;

  TSqlDb = class
  private
    FDb: psqlite3;
  public
    constructor Create(const APath: string);
    destructor Destroy; override;
    procedure Exec(const ASql: string; const AArgs: array of const);
    { binds AArgs first, then each blob as the following parameters }
    procedure ExecBlobs(const ASql: string; const AArgs: array of const; const ABlobs: array of TBytes);
    procedure ExecScript(const ASql: string);
    function Query(const ASql: string; const AArgs: array of const): TSqlStmt;
    function ScalarInt(const ASql: string; const AArgs: array of const; ADefault: Int64 = 0): Int64;
    function ScalarStr(const ASql: string; const AArgs: array of const; const ADefault: string = ''): string;
    function LastId: Int64;
  end;

implementation

const
  SQLITE_OK = 0;
  SQLITE_ROW = 100;
  SQLITE_DONE = 101;
  SQLITE_TRANSIENT = Pointer(-1);
  {$IF DEFINED(MSWINDOWS)}
  LibNames: array[0..0] of string = ('sqlite3.dll');
  {$ELSEIF DEFINED(DARWIN) OR DEFINED(MACOS)}
  LibNames: array[0..0] of string = ('libsqlite3.dylib');
  {$ELSE}
  LibNames: array[0..1] of string = ('libsqlite3.so.0', 'libsqlite3.so');
  {$IFEND}

type
  TSqliteCallback = function(AData: Pointer; ACols: cint; AValues, ANames: PPAnsiChar): cint; cdecl;

var
  sqlite3_open: function(AFileName: PAnsiChar; out ADb: psqlite3): cint; cdecl;
  sqlite3_close: function(ADb: psqlite3): cint; cdecl;
  sqlite3_errmsg: function(ADb: psqlite3): PAnsiChar; cdecl;
  sqlite3_busy_timeout: function(ADb: psqlite3; AMs: cint): cint; cdecl;
  sqlite3_exec: function(ADb: psqlite3; ASql: PAnsiChar; ACallback: TSqliteCallback; AData: Pointer;
    AErrMsg: PPAnsiChar): cint; cdecl;
  sqlite3_free: procedure(P: Pointer); cdecl;
  sqlite3_prepare_v2: function(ADb: psqlite3; ASql: PAnsiChar; ABytes: cint; out AStmt: psqlite3_stmt;
    ATail: PPAnsiChar): cint; cdecl;
  sqlite3_finalize: function(AStmt: psqlite3_stmt): cint; cdecl;
  sqlite3_step: function(AStmt: psqlite3_stmt): cint; cdecl;
  sqlite3_bind_int64: function(AStmt: psqlite3_stmt; AIndex: cint; AValue: Int64): cint; cdecl;
  sqlite3_bind_double: function(AStmt: psqlite3_stmt; AIndex: cint; AValue: Double): cint; cdecl;
  sqlite3_bind_null: function(AStmt: psqlite3_stmt; AIndex: cint): cint; cdecl;
  sqlite3_bind_text: function(AStmt: psqlite3_stmt; AIndex: cint; AText: PAnsiChar; ABytes: cint;
    ADestructor: Pointer): cint; cdecl;
  sqlite3_bind_blob: function(AStmt: psqlite3_stmt; AIndex: cint; AData: Pointer; ABytes: cint;
    ADestructor: Pointer): cint; cdecl;
  sqlite3_column_int64: function(AStmt: psqlite3_stmt; ACol: cint): Int64; cdecl;
  sqlite3_column_double: function(AStmt: psqlite3_stmt; ACol: cint): Double; cdecl;
  sqlite3_column_text: function(AStmt: psqlite3_stmt; ACol: cint): PAnsiChar; cdecl;
  sqlite3_column_blob: function(AStmt: psqlite3_stmt; ACol: cint): Pointer; cdecl;
  sqlite3_column_bytes: function(AStmt: psqlite3_stmt; ACol: cint): cint; cdecl;
  sqlite3_last_insert_rowid: function(ADb: psqlite3): Int64; cdecl;

  GLib: TLibHandle = NilLib;

procedure EnsureLib;
var
  LName, LTried, LMissing: string;

  procedure Bind(var AProc; const ASym: string);
  begin
    Pointer(AProc) := LibSymbol(GLib, ASym);
    if Pointer(AProc) = nil then
      LMissing := LMissing + ' ' + ASym;
  end;

begin
  if GLib <> NilLib then
    Exit;
  LTried := '';
  for LName in LibNames do
  begin
    { next to the executable first (Windows ships sqlite3.dll there), then the system }
    GLib := LibLoad(ExtractFilePath(ParamStr(0)) + LName);
    if GLib = NilLib then
      GLib := LibLoad(LName);
    if GLib <> NilLib then
      Break;
    LTried := LTried + ' ' + LName;
  end;
  if GLib = NilLib then
    raise ESqlite.Create('could not load the SQLite library (tried' + LTried + '): ' + LibError);
  LMissing := '';
  Bind(sqlite3_open, 'sqlite3_open');
  Bind(sqlite3_close, 'sqlite3_close');
  Bind(sqlite3_errmsg, 'sqlite3_errmsg');
  Bind(sqlite3_busy_timeout, 'sqlite3_busy_timeout');
  Bind(sqlite3_exec, 'sqlite3_exec');
  Bind(sqlite3_free, 'sqlite3_free');
  Bind(sqlite3_prepare_v2, 'sqlite3_prepare_v2');
  Bind(sqlite3_finalize, 'sqlite3_finalize');
  Bind(sqlite3_step, 'sqlite3_step');
  Bind(sqlite3_bind_int64, 'sqlite3_bind_int64');
  Bind(sqlite3_bind_double, 'sqlite3_bind_double');
  Bind(sqlite3_bind_null, 'sqlite3_bind_null');
  Bind(sqlite3_bind_text, 'sqlite3_bind_text');
  Bind(sqlite3_bind_blob, 'sqlite3_bind_blob');
  Bind(sqlite3_column_int64, 'sqlite3_column_int64');
  Bind(sqlite3_column_double, 'sqlite3_column_double');
  Bind(sqlite3_column_text, 'sqlite3_column_text');
  Bind(sqlite3_column_blob, 'sqlite3_column_blob');
  Bind(sqlite3_column_bytes, 'sqlite3_column_bytes');
  Bind(sqlite3_last_insert_rowid, 'sqlite3_last_insert_rowid');
  if LMissing <> '' then
  begin
    LibFree(GLib);
    GLib := NilLib;
    raise ESqlite.Create('the SQLite library lacks' + LMissing);
  end;
end;

procedure Check(ADb: psqlite3; ARc: cint; const AWhat: string);
begin
  if not (ARc in [SQLITE_OK, SQLITE_ROW, SQLITE_DONE]) then
    raise ESqlite.CreateFmt('%s: %s (%d)', [AWhat, FromUtf8(sqlite3_errmsg(ADb)), ARc]);
end;

{ TSqlStmt }

constructor TSqlStmt.Create(ADb: psqlite3; const ASql: string; const AArgs: array of const);
var
  I: Integer;
  S: UTF8String;
begin
  FDb := ADb;
  Check(FDb, sqlite3_prepare_v2(FDb, PAnsiChar(ToUtf8(ASql)), -1, FStmt, nil), 'prepare "' + ASql + '"');
  for I := 0 to High(AArgs) do
    case AArgs[I].VType of
      vtInteger: sqlite3_bind_int64(FStmt, I + 1, AArgs[I].VInteger);
      vtInt64: sqlite3_bind_int64(FStmt, I + 1, AArgs[I].VInt64^);
      vtBoolean: sqlite3_bind_int64(FStmt, I + 1, Ord(AArgs[I].VBoolean));
      vtExtended: sqlite3_bind_double(FStmt, I + 1, AArgs[I].VExtended^);
      vtPointer: sqlite3_bind_null(FStmt, I + 1);
    else
      begin
        case AArgs[I].VType of
          vtAnsiString: S := ToUtf8(string(AnsiString(AArgs[I].VAnsiString)));
          vtUnicodeString: S := UTF8Encode(UnicodeString(AArgs[I].VUnicodeString));
          vtString: S := ToUtf8(string(AArgs[I].VString^));
          vtChar: S := ToUtf8(string(AArgs[I].VChar));
          vtWideChar: S := UTF8Encode(UnicodeString(AArgs[I].VWideChar));
        else
          raise ESqlite.CreateFmt('unsupported bind type %d', [AArgs[I].VType]);
        end;
        sqlite3_bind_text(FStmt, I + 1, PAnsiChar(S), Length(S), SQLITE_TRANSIENT);
      end;
    end;
end;

destructor TSqlStmt.Destroy;
begin
  if FStmt <> nil then
    sqlite3_finalize(FStmt);
  inherited Destroy;
end;

function TSqlStmt.Step: Boolean;
var
  LRc: cint;
begin
  LRc := sqlite3_step(FStmt);
  Check(FDb, LRc, 'step');
  Result := LRc = SQLITE_ROW;
end;

function TSqlStmt.Int(ACol: Integer): Int64;
begin
  Result := sqlite3_column_int64(FStmt, ACol);
end;

function TSqlStmt.Str(ACol: Integer): string;
var
  P: PAnsiChar;
begin
  P := sqlite3_column_text(FStmt, ACol);
  if P = nil then
    Result := ''
  else
    Result := FromUtf8(P, sqlite3_column_bytes(FStmt, ACol));
end;

function TSqlStmt.Float(ACol: Integer): Double;
begin
  Result := sqlite3_column_double(FStmt, ACol);
end;

function TSqlStmt.Blob(ACol: Integer): TBytes;
var
  N: Integer;
begin
  N := sqlite3_column_bytes(FStmt, ACol);
  SetLength(Result, N);
  if N > 0 then
    Move(sqlite3_column_blob(FStmt, ACol)^, Result[0], N);
end;

procedure TSqlStmt.BindBlob(AIndex: Integer; const AData: TBytes);
begin
  if Length(AData) = 0 then
    sqlite3_bind_null(FStmt, AIndex)
  else
    sqlite3_bind_blob(FStmt, AIndex, @AData[0], Length(AData), SQLITE_TRANSIENT);
end;

{ TSqlDb }

constructor TSqlDb.Create(const APath: string);
begin
  EnsureLib;
  Check(nil, sqlite3_open(PAnsiChar(ToUtf8(APath)), FDb), 'open ' + APath);
  sqlite3_busy_timeout(FDb, 5000);
  ExecScript('PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;');
end;

destructor TSqlDb.Destroy;
begin
  if FDb <> nil then
    sqlite3_close(FDb);
  inherited Destroy;
end;

procedure TSqlDb.Exec(const ASql: string; const AArgs: array of const);
var
  LStmt: TSqlStmt;
begin
  LStmt := TSqlStmt.Create(FDb, ASql, AArgs);
  try
    LStmt.Step;
  finally
    LStmt.Free;
  end;
end;

procedure TSqlDb.ExecBlobs(const ASql: string; const AArgs: array of const; const ABlobs: array of TBytes);
var
  LStmt: TSqlStmt;
  I: Integer;
begin
  LStmt := TSqlStmt.Create(FDb, ASql, AArgs);
  try
    for I := 0 to High(ABlobs) do
      LStmt.BindBlob(Length(AArgs) + I + 1, ABlobs[I]);
    LStmt.Step;
  finally
    LStmt.Free;
  end;
end;

procedure TSqlDb.ExecScript(const ASql: string);
var
  LErr: PAnsiChar;
  LMsg: string;
begin
  LErr := nil;
  if sqlite3_exec(FDb, PAnsiChar(ToUtf8(ASql)), nil, nil, @LErr) <> SQLITE_OK then
  begin
    LMsg := FromUtf8(LErr);
    sqlite3_free(LErr);
    raise ESqlite.Create('exec: ' + LMsg);
  end;
end;

function TSqlDb.Query(const ASql: string; const AArgs: array of const): TSqlStmt;
begin
  Result := TSqlStmt.Create(FDb, ASql, AArgs);
end;

function TSqlDb.ScalarInt(const ASql: string; const AArgs: array of const; ADefault: Int64): Int64;
var
  LStmt: TSqlStmt;
begin
  LStmt := Query(ASql, AArgs);
  try
    if LStmt.Step then
      Result := LStmt.Int(0)
    else
      Result := ADefault;
  finally
    LStmt.Free;
  end;
end;

function TSqlDb.ScalarStr(const ASql: string; const AArgs: array of const; const ADefault: string): string;
var
  LStmt: TSqlStmt;
begin
  LStmt := Query(ASql, AArgs);
  try
    if LStmt.Step then
      Result := LStmt.Str(0)
    else
      Result := ADefault;
  finally
    LStmt.Free;
  end;
end;

function TSqlDb.LastId: Int64;
begin
  Result := sqlite3_last_insert_rowid(FDb);
end;

end.
