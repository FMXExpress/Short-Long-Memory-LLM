program json_test;

(* Mem.Json: parsing, escapes, numbers, ownership, and output that reads back the same.
   Runs under Free Pascal and Delphi. *)

{$I ../memagent.inc}
{$APPTYPE CONSOLE}

uses
  Mem.Utf8, SysUtils, Classes, Mem.Json, Mem.Text;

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

function Raises(const AText: string): Boolean;
var
  D: TJSONData;
begin
  Result := False;
  try
    D := GetJSON(AText);
    D.Free;
  except
    on EJSON do
      Result := True;
  end;
end;

{ the UTF-8 bytes of S in hex, whatever the string type }
function Utf8Of(const S: string): string;
var
  B: UTF8String;
  I: Integer;
begin
  B := ToUtf8(S);
  Result := '';
  for I := 1 to Length(B) do
    Result := Result + IntToHex(Ord(B[I]), 2);
end;

var
  D, E: TJSONData;
  O: TJSONObject;
  A: TJSONArray;
  S: TBytesStream;
  LSmall: Double;
begin
  LSmall := 1.5E-7;
  { objects, arrays and the typed getters }
  D := GetJSON(' {"a": 1, "b": [true, false, null], "c": {"d": "x"}, "e": 2.5, "f": -7, "g": 12345678901234} ');
  try
    O := D as TJSONObject;
    Check(O.Count = 6, 'object count');
    Check(O.Get('a', 0) = 1, 'Get integer');
    Check(O.Get('missing', 42) = 42, 'Get default');
    Check(O.Get('a', 'dflt') = 'dflt', 'Get string of a number gives the default');
    Check(O.Get('e', 0.0) = 2.5, 'Get float');
    Check(O.Get('a', 0.0) = 1.0, 'Get float of an integer');
    Check(O.Get('f', Int64(0)) = -7, 'Get negative');
    Check(O.Get('g', Int64(0)) = 12345678901234, 'Get Int64');
    Check(O.Arrays['b'].Count = 3, 'array count');
    Check(O.Arrays['b'][0].AsBoolean, 'true');
    Check(not O.Arrays['b'].Items[1].AsBoolean, 'false');
    Check(O.Arrays['b'][2].IsNull, 'null');
    Check(O.Objects['c'].Strings['d'] = 'x', 'nested object');
    Check(O.Find('c', jtObject) <> nil, 'Find with type');
    Check(O.Find('c', jtArray) = nil, 'Find with the wrong type');
    Check(O.Find('zz') = nil, 'Find missing');
    Check(O.Names[2] = 'c', 'Names');
    Check(O.IndexOfName('e') = 3, 'IndexOfName');
    Check(O.AsJSON = '{"a":1,"b":[true,false,null],"c":{"d":"x"},"e":2.5,"f":-7,"g":12345678901234}', 'AsJSON: ' + O.AsJSON);
    try
      O.Objects['a'].Count;
      Check(False, 'Objects of a number raises');
    except
      on EJSON do
        Check(True, '');
    end;
    try
      O.Arrays['nope'].Count;
      Check(False, 'Arrays of a missing name raises');
    except
      on EJSON do
        Check(True, '');
    end;
    { Extract hands over ownership; Delete frees }
    E := O.Extract('c');
    Check((E is TJSONObject) and (O.Find('c') = nil) and (O.Count = 5), 'Extract');
    Check(O.Get('e', 0.0) = 2.5, 'lookups after Extract');
    E.Free;
    O.Delete('a');
    Check((O.Find('a') = nil) and (O.Get('f', 0) = -7), 'Delete');
    { adding a name again replaces it }
    O.Add('f', 'now a string');
    Check((O.Count = 4) and (O.Get('f', '') = 'now a string'), 'Add replaces');
    E := O.Clone;
    Check(E.AsJSON = O.AsJSON, 'Clone');
    E.Free;
  finally
    D.Free;
  end;

  { escapes, \u and surrogate pairs, raw UTF-8 }
  D := GetJSON('"a\"b\\c\/d\n\té€😀 Zoë"');
  try
    Check(D.JSONType = jtString, 'string type');
    Check(Utf8Of(D.AsString) = Utf8Of('a"b\c/d'#10#9) + 'C3A9' + 'E282AC' + 'F09F9880' + Utf8Of(' Zo') + 'C3AB',
      'unescape: ' + Utf8Of(D.AsString));
    E := GetJSON(D.AsJSON);
    Check(E.AsString = D.AsString, 'string round trip');
    E.Free;
  finally
    D.Free;
  end;
  Check(JSONQuote('x"y'#10#1) = '"x\"y\n\u0001"', 'JSONQuote');
  Check(StringToJSONString('a/b"') = 'a/b\"', 'StringToJSONString');

  { numbers }
  D := GetJSON('[0, -0.5, 1e3, 1.5E-7, 0.1, 9223372036854775807]');
  try
    A := D as TJSONArray;
    Check(A[0].AsInteger = 0, 'zero');
    Check(A[1].AsFloat = -0.5, 'negative float');
    Check(A[2].AsFloat = 1000, 'exponent');
    Check(A[3].AsFloat = LSmall, 'small exponent');
    Check(A[4].AsJSON = '0.1', 'shortest float: ' + A[4].AsJSON);
    Check(A[5].AsInt64 = High(Int64), 'max Int64');
    E := GetJSON(A.AsJSON);
    Check((E as TJSONArray)[3].AsFloat = LSmall, 'float round trip: ' + A.AsJSON);
    E.Free;
  finally
    D.Free;
  end;

  { building }
  O := TJSONObject.Create(['role', 'user', 'n', 3, 'ok', True, 'x', 0.25, 'list', TJSONArray.Create(['a', 1])]);
  try
    O.Add('none', TJSONData(nil));
    Check(O.AsJSON = '{"role":"user","n":3,"ok":true,"x":0.25,"list":["a",1],"none":null}', 'Create pairs: ' + O.AsJSON);
    Check(O.FormatJSON = '{'#10'  "role": "user",'#10'  "n": 3,'#10'  "ok": true,'#10'  "x": 0.25,'#10 +
      '  "list": ['#10'    "a",'#10'    1'#10'  ],'#10'  "none": null'#10'}', 'FormatJSON: ' + O.FormatJSON);
  finally
    O.Free;
  end;

  { streams, BOM, empty input, errors }
  S := TBytesStream.Create(TBytes.Create($EF, $BB, $BF, Ord('{'), Ord('"'), Ord('k'), Ord('"'), Ord(':'),
    Ord('"'), Ord('v'), Ord('"'), Ord('}')));
  try
    D := GetJSON(S);
    Check((D as TJSONObject).Get('k', '') = 'v', 'stream with BOM');
    D.Free;
  finally
    S.Free;
  end;
  Check(GetJSON('  ') = nil, 'blank is nil');
  Check(Raises('{"a":1} x'), 'text after the value');
  Check(Raises('{"a":1,}'), 'trailing comma');
  Check(Raises('{"a" 1}'), 'missing colon');
  Check(Raises('[1, 2'), 'unterminated array');
  Check(Raises('"abc'), 'unterminated string');
  Check(Raises('tru'), 'bad literal');
  Check(Raises('{a:1}'), 'unquoted name');
  Check(Raises('"\x"'), 'bad escape');

  WriteLn(Format('json_test: %d/%d checks passed', [GPass, GPass + GFail]));
  if GFail > 0 then
    Halt(1);
end.
