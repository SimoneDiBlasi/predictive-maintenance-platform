using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Exceptions;

/// <summary>
/// Represents an exception raised when authentication is required or invalid.
/// </summary>
public sealed class UnauthorizedException : ApplicationException
{
    public UnauthorizedException(string message)
        : base(message)
    {
    }
}
