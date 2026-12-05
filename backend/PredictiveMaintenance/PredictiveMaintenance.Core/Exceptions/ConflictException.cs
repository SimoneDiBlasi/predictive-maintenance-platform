using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Exceptions;

/// <summary>
/// Represents an exception raised when an operation conflicts with the current resource state.
/// </summary>
public sealed class ConflictException : ApplicationException
{
    public ConflictException(string message)
        : base(message)
    {
    }
}
