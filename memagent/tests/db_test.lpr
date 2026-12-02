program db_test;

(* Mem.Db: open, write, read back text (non-ASCII included), numbers and blobs, and
   the error path. Runs under Free Pascal and Delphi. *)

{$I ../memagent.inc}
{$APPTYPE CONSOLE}

uses
  Mem.Utf8, SysUtils, Mem.Compat, Mem.Db;

var
  GPass, GFail: Integer;

procedure Check(ACond: Boolean; const AWhat: string);
begin
  if ACond then
    Inc(GPass)
  else
  begin
    Inc(GFail);
    WriteLn('FAIL ', AWhat);
  end;
end;

var
  LPath, LZoe: string;
  Db: TSqlDb;
  Q: TSqlStmt;
  B: TBytes;
begin
  LPath := GetTempDir + 'memagent_db_test_' + IntToStr(GetProcessID) + '.db';
  DeleteFile(LPath);
  LZoe := 'Zo' + {$IFDEF UNICODE}#$00EB{$ELSE}#$C3#$AB{$ENDIF} + ' ' +
    {$IFDEF UNICODE}#$D83D#$DE00{$ELSE}#$F0#$9F#$98#$80{$ENDIF};
  Db := TSqlDb.Create(LPath);
  try
    Db.ExecScript('CREATE TABLE t(id INTEGER PRIMARY KEY, s TEXT, f REAL, b BLOB);');
    Db.Exec('INSERT INTO t(s, f) VALUES(?, ?)', [LZoe, 0.25]);
    Check(Db.LastId = 1, 'LastId');
    SetLength(B, 3);
    B[0] := 0; B[1] := 255; B[2] := 7;
    Db.ExecBlobs('INSERT INTO t(s, f, b) VALUES(?, ?, ?)', ['two', 2], [B]);
    Check(Db.ScalarInt('SELECT count(*) FROM t', []) = 2, 'count');
    Check(Db.ScalarStr('SELECT s FROM t WHERE id = ?', [1]) = LZoe, 'non-ASCII text round trip');
    Check(Db.ScalarInt('SELECT length(s) FROM t WHERE id = 1', []) = 5, 'stored as UTF-8 (5 characters)');
    Check(Db.ScalarInt('SELECT length(CAST(s AS BLOB)) FROM t WHERE id = 1', []) = 9, 'stored as UTF-8 (9 bytes)');
    Check(Db.ScalarStr('SELECT s FROM t WHERE s LIKE ?', ['Zo%']) = LZoe, 'bound pattern');
    Q := Db.Query('SELECT f, b FROM t ORDER BY id', []);
    try
      Check(Q.Step and (Q.Float(0) = 0.25) and (Length(Q.Blob(1)) = 0), 'first row');
      Check(Q.Step and (Q.Float(0) = 2) and (Length(Q.Blob(1)) = 3) and (Q.Blob(1)[1] = 255), 'blob row');
      Check(not Q.Step, 'end of rows');
    finally
      Q.Free;
    end;
    try
      Db.Exec('INSERT INTO nope VALUES(1)', []);
      Check(False, 'a bad statement raises');
    except
      on E: ESqlite do
        Check(Pos('no such table', E.Message) > 0, 'error text: ' + E.Message);
    end;
  finally
    Db.Free;
  end;
  DeleteFile(LPath);
  DeleteFile(LPath + '-wal');
  DeleteFile(LPath + '-shm');
  WriteLn(Format('db_test: %d/%d checks passed', [GPass, GPass + GFail]));
  if GFail > 0 then
    Halt(1);
end.
